# Buddhist-RAFT-LoRA：大乘经论混合 RAG 造数与 DeepSeek-V2-Lite 微调

本项目面向现代生活情境下的佛法禅理问答任务，基于 **CBETA 15 部大乘与禅观经论**及 **105 则禅宗灯录公案**，构建了从**原典清洗切片、白话语义增强、多级频次均衡混合检索、RAFT（Retrieval-Augmented Fine-Tuning）受控数据合成**到 **`DeepSeek-V2-Lite-Chat`（MoE + MLA）LoRA 微调**的完整流水线。

---

## 目录结构

```text
.
├── pyproject.toml                   # Python 环境与依赖声明 (uv)
├── scripts/
│   └── download_data.sh             # CBETA 15 部经论数据下载与解压脚本
├── rag/
│   ├── paths.py                     # 路径与模型环境变量配置
│   ├── koan_pool.py                 # 105 则禅宗灯录公案池
│   ├── build_corpus.py              # 经论清洗、繁转简与父子双层切片
│   ├── contextual_and_questions.py  # 切片白话义理卡生成 + 12 类场景提问生成
│   ├── build_index.py               # 向量/BM25 建库 + 提问池 0.85 余弦分层去重切分
│   ├── retriever.py                 # Embedding + BM25 + RRF + Reranker + 三级曝光均衡检索器
│   └── attach_contexts.py           # 为提问池挂载跨经双正例、同主题干扰项与公案
├── synth/
│   ├── synthesize_dataset.py        # RAFT 混合数据受控合成（75% 开卷 + 25% 闭卷 + Verifier 质检）
│   ├── export_splits.py             # 切分导出标准 train / val / test_100 数据集
│   └── run_data_pipeline.sh         # 全流程一键造数脚本
├── train/
│   ├── train_swift_lora.py          # 基于 ms-swift + PEFT 的 DeepSeek-V2-Lite-Chat LoRA 微调与合并
│   └── run_lora_deepseek_v2_lite.sh # 一键微调启动脚本
└── utils/
    ├── runtime.py                   # CPU 线程上限控制与资源监控钩子
    └── telemetry.py                 # 阶段耗时、吞吐与显存峰值记录工具
```

---

## 1. 环境部署与模型准备

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 环境。

### 1.1 安装依赖环境

```bash
# 1. 创建虚拟环境并安装基础数据处理、检索与 LoRA 微调依赖
uv venv .venv --python 3.11
source .venv/bin/activate
uv sync --extra train

# 2. 若在同一环境中运行 Teacher vLLM 推理服务，可额外安装 vllm 扩展（或使用独立的 vLLM 环境）
uv sync --extra train --extra vllm
```

### 1.2 准备本地模型路径说明

运行前默认已在本地准备好以下模型权重，后续命令中的路径占位符含义如下：

| 占位符 / 环境变量 | 对应模型 | 用途说明 |
|---|---|---|
| `<PATH_TO_QWEN3.8_27B>` (`TEACHER_MODEL_PATH`) | `Qwen/Qwen3.8-27B` | 生成切片白话义理卡、12 类场景提问及合成 RAFT 回答 |
| `<PATH_TO_QWEN3_EMBEDDING_4B>` (`EMBED_MODEL`) | `Qwen/Qwen3-Embedding-4B` | 经论子切片/公案稠密向量编码与提问余弦去重 |
| `<PATH_TO_QWEN3_RERANKER_0.6B>` (`RERANK_MODEL`) | `Qwen/Qwen3-Reranker-0.6B` | 候选经文切片交叉注意力精排 |
| `<PATH_TO_DEEPSEEK_V2_LITE_CHAT>` (`MODEL_PATH`) | `deepseek-ai/DeepSeek-V2-Lite-Chat` | 待微调的学生 MoE 基座模型 |
| `<PATH_TO_LORA_OUTPUT>` (`OUTPUT_DIR` / `MERGED_DIR`) | 自定义输出目录 | 存放 LoRA Checkpoint 及合并后的完整 `bf16` 模型 |

---

## 2. 原始经论数据下载与解压

语料涵盖 CBETA 大正藏 15 部核心大乘与禅观经论：《金刚经》（`T0235`）、《妙法莲华经》（`T0262`）、《无量义经》（`T0276`）、《佛说观普贤菩萨行法经》（`T0277`）、《大般涅槃经·北本》（`T0374`）、《大般涅槃经·南本》（`T0375`）、《楞伽经》（`T0670`）、《圆觉经》（`T0842`）、《楞严经》（`T0945`）、《大智度论》（`T1509`）、《大乘起信论》（`T1666`）、《摩诃止观》（`T1911`）、《修习止观坐禅法要》（`T1915`）、《四教义》（`T1929`）、《六祖坛经》（`T2008`）。

执行脚本即可自动下载并解压至仓库根目录下的 `data/` 文件夹：

```bash
bash scripts/download_data.sh
```

脚本内部等价于在 `data/` 目录下执行：

```bash
mkdir -p data && cd data
for id in T0945 T0670 T0842 T0235 T2008 T1666 T0262 T0276 T0277 T1509 T1915 T1929 T1911 T0374 T0375; do
    curl -fSL -o "${id}.txt.zip" "https://cbdata.dila.edu.tw/stable/download/text/${id}.txt.zip"
    mkdir -p "${id}"
    unzip -oq "${id}.txt.zip" -d "${id}"
    rm -f "${id}.txt.zip"
done
```

---

## 3. 数据构建流水线（RAG + RAFT 造数）

### 方式一：一键运行全流程造数脚本

```bash
CUDA_VISIBLE_DEVICES=0,1 \
TEACHER_MODEL_PATH="<PATH_TO_QWEN3.8_27B>" \
EMBED_MODEL="<PATH_TO_QWEN3_EMBEDDING_4B>" \
RERANK_MODEL="<PATH_TO_QWEN3_RERANKER_0.6B>" \
bash synth/run_data_pipeline.sh
```

### 方式二：分步执行关键步骤

#### Step 1：经论清洗与父子双层切片

剥离历代序跋碑铭、音译陀罗尼咒语与非正文附录，完成繁转简与佛典异体字规范化，切分为子块（200–280 字，用于细粒度召回）与父块（600–800 字，带经卷品名出处，用于喂入生成上下文），并导出 105 则灯录公案池：

```bash
uv run python -u rag/build_corpus.py
```

#### Step 2：切片白话义理增强与 12 类场景提问生成

启动 Teacher 模型 `vLLM` 服务，为全部子切片生成现代白话义理摘要与主题标签（弥合现代生活提问与古汉语经文之间的语义鸿沟），同时围绕 12 大现实困扰主题按具体场景生成第一人称提问池：

```bash
# 终端 1：启动 Teacher vLLM 服务
CUDA_VISIBLE_DEVICES=0,1 uv run vllm serve "<PATH_TO_QWEN3.8_27B>" \
    --host 127.0.0.1 --port 18905 \
    --tensor-parallel-size 2 --dtype bfloat16 \
    --language-model-only --max-model-len 8192 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --served-model-name "Qwen/Qwen3.8-27B"

# 终端 2：生成白话义理卡与原始提问池
uv run python -u rag/contextual_and_questions.py \
    --api_url "http://127.0.0.1:18905/v1/chat/completions" \
    --model "Qwen/Qwen3.8-27B" \
    --concurrency 24 \
    --per_scene 32
```

> 步骤完成后请关闭 `vLLM` 服务释放显存，再进行下一步向量编码与检索挂载。

#### Step 3：混合索引构建与提问池 0.85 余弦分层去重

对“白话义理 + 标签 + 原典子切片”构建稠密向量与 BM25 双路索引，并对原始提问池按 `0.85` 余弦相似度阈值执行**按主题轮转（Round-Robin）分层去重**，切分为训练集（`2,850`）、验证集（`150`）与独立预留集（`100`）：

```bash
CUDA_VISIBLE_DEVICES=0 \
EMBED_MODEL="<PATH_TO_QWEN3_EMBEDDING_4B>" \
uv run python -u rag/build_index.py
```

#### Step 4：15 部经论三级曝光均衡检索挂载

通过 `Embedding + BM25 + RRF + Reranker` 混合检索为每条提问挂载上下文：包含 **2 条来自不同经典的互补父块正例**、**1 条同主题干扰项**以及 **1 则灯录公案**，同时启用“切片 + 经书（南北本《涅槃经》同源归并）+ 公案”三级对数曝光频次惩罚，消除大部头经论马太效应：

```bash
CUDA_VISIBLE_DEVICES=0 \
EMBED_MODEL="<PATH_TO_QWEN3_EMBEDDING_4B>" \
RERANK_MODEL="<PATH_TO_QWEN3_RERANKER_0.6B>" \
uv run python -u rag/attach_contexts.py
```

#### Step 5：RAFT 混合数据受控合成与自动质检

重新启动 Teacher `vLLM` 服务，按 **75% 开卷（含打乱顺序的正例与干扰项）+ 25% 闭卷（纯问题内化义理口吻）** 合成禅师回答。内置 `Verifier` 逐条校验：**字数严格 ≤ 400 字、直引号引文 100% 逐字匹配原典正例、干扰项零泄漏、开卷明确点出《经名》、零“根据参考资料”阅读理解腔**，未通过样本自动带纠错提示重采（最多 3 次）：

```bash
uv run python -u synth/synthesize_dataset.py \
    --api_url "http://127.0.0.1:18905/v1/chat/completions" \
    --model "Qwen/Qwen3.8-27B" \
    --splits "train,val" \
    --concurrency 16 \
    --out outputs/synth/raft_3000.jsonl \
    --stats outputs/synth/synthesis_verifier_stats.json
```

#### Step 6：导出标准训练 / 验证数据集

```bash
uv run python -u synth/export_splits.py
# 输出产物：
#   outputs/synth/train.jsonl
#   outputs/synth/val.jsonl
#   outputs/synth/test_100.jsonl
```

---

## 4. 模型微调（`DeepSeek-V2-Lite-Chat` LoRA）

针对 `DeepSeek-V2-Lite-Chat` 的 **MLA 注意力层 + 共享专家 + 64 路路由 MoE 专家参数（`gate_up_proj` / `down_proj`）** 全量挂载 LoRA（`r=16, alpha=32`），仅对 `assistant` 回复计算交叉熵 Loss（`system` 与 `user` 侧检索材料全部 mask 为 `-100`）。训练期间每 5 步记录训练指标，每 25 步分别评估总验证集、开卷子集与闭卷子集 Loss，并在训练结束后自动执行 `merge_and_unload()` 导出完整 `bf16` 模型。

### 一键启动微调

```bash
CUDA_VISIBLE_DEVICES=0,1 \
MODEL_PATH="<PATH_TO_DEEPSEEK_V2_LITE_CHAT>" \
OUTPUT_DIR="<PATH_TO_LORA_OUTPUT>/checkpoints" \
MERGED_DIR="<PATH_TO_LORA_OUTPUT>/merged_model" \
bash train/run_lora_deepseek_v2_lite.sh
```

### 直接调用 Python 训练入口（支持自定义超参）

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run python -u train/train_swift_lora.py \
    --model_path "<PATH_TO_DEEPSEEK_V2_LITE_CHAT>" \
    --train_file outputs/synth/train.jsonl \
    --val_file outputs/synth/val.jsonl \
    --output_dir "<PATH_TO_LORA_OUTPUT>/checkpoints" \
    --merged_dir "<PATH_TO_LORA_OUTPUT>/merged_model" \
    --telemetry_dir outputs/telemetry \
    --epochs 3.0 \
    --lr 1e-4 \
    --per_device_batch_size 2 \
    --grad_accum 8 \
    --max_length 2816 \
    --lora_r 16 \
    --lora_alpha 32
```

---

## 5. 实验结果

<!-- 待实验完成后填写 -->
