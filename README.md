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
├── assets/
│   └── figures/                     # README 用实验图表（PNG）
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

针对 `DeepSeek-V2-Lite-Chat` 挂载 LoRA（`r=16, alpha=32, dropout=0.0`）：默认覆盖全部线性层中的 **MLA 注意力投影、稠密前馈与共享专家**；当可见显存合计 **≥ 50 GiB** 时，额外挂载 64 路路由专家的 `gate_up_proj` / `down_proj`（单卡 40GB 不挂路由专家，以免 2560 长度反向传播 OOM）。仅对 `assistant` 回复计算交叉熵 Loss（`system` 与 `user` 侧检索材料全部 mask 为 `-100`）。训练期间每 5 步记录训练指标，每 25 步分别评估总验证集、开卷子集与闭卷子集 Loss，并在训练结束后合并导出完整 `bf16` 模型。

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

以下结果来自完整一轮 **15 部经论 RAG + RAFT 造数 → DeepSeek-V2-Lite-Chat LoRA → 100 题 `±LoRA × ±RAG` 消融**。教师为 `Qwen3.8-27B`，检索为 Embedding-4B + BM25 + Reranker-0.6B。造数使用 2×A100-40GB；微调与评测使用 1×A100-40GB（未挂路由专家 LoRA，可训练参数约 **3.58 亿 / 2.23%**）。

### 5.1 数据集质量（相对早期闭卷基线）

| 指标 | 早期 Base `Qwen3.8-27B` 闭卷 100 条 | 最终 RAFT 合成数据（2,979 条） |
|---|---|---|
| ≤400 字达标率 | 12% | **100%** |
| 「善哉 / 阿弥陀佛」开场 | 100% | **0%** |
| 「知幻即离」复读 | 69% | **0.34%** |
| 「凡所有相」复读 | 61% | **0.20%** |
| 直引号引文逐字命中 | 未受控 | **100%（3,823 / 3,823）** |
| 开卷点出《经名》 | — | **100%** |
| 「根据参考资料」泄漏 | — | **0%** |
| 公案覆盖 | 6% 提及 | **105 / 105** |
| 经论覆盖 | 记忆偏科 | **15 / 15** |

切分：`train=2,831` / `val=148` / 独立 `test=100`（题号与原文零重叠）。开卷 : 闭卷 ≈ 2,245 : 734。造数主链路（清洗→白话卡→提问→索引→挂载→合成）合计约 **1 小时 39 分**。

### 5.2 训练收敛

3 epoch、531 step、墙钟约 **3 小时 47 分**，峰值显存约 40 GB。

| 指标 | Step 0 | Step 531 |
|---|---:|---:|
| 验证总损失 | 2.850 | **1.359** |
| 开卷验证损失 | 2.777 | **1.257** |
| 闭卷验证损失 | 3.062 | **1.679** |
| 训练损失 | 2.894 | **~0.83** |

![训练损失与学习率](assets/figures/fig1_training_loss_lr.png)

![流水线各阶段耗时](assets/figures/fig2_pipeline_time_breakdown.png)

### 5.3 100 题消融（`±LoRA × ±RAG`）

| 评测组 | ≤400 字 | 引文逐字匹配 | 无阅读理解腔 | 「根据参考资料」 | Top-5 金句复读 | 公案化用 |
|---|---:|---:|---:|---:|---:|---:|
| Base-Closed | 83% | 83.9%* | 99% | 7% | 15% | 0% |
| Base-RAG | 45% | 68.8% | 86% | **27%** | 23% | 27% |
| LoRA-Closed | 86% | 42.6% | **100%** | **0%** | **1%** | 62% |
| **LoRA-RAG** | **98%** | **98.5%** | **100%** | **0%** | **1%** | **75%** |

\*Base-Closed 的高匹配率主要来自少数熟经熟句，经论覆盖很窄。

解读：只加检索会出现阅读理解腔；只微调口吻好但闭卷默写长尾经句吃力；**RAFT 微调 + 在线 RAG** 同时拿到引文真实性和禅师口吻。评测约 24 分钟、400 次生成。

![四组消融汇总](assets/figures/fig5_ablation_2x2_summary.png)

![经论覆盖对比](assets/figures/fig3_sutra_coverage_comparison.png)

![引文多样性（Lorenz）](assets/figures/fig4_quote_diversity_curve.png)

![推理延迟拆解](assets/figures/fig6_inference_latency_breakdown.png)

### 5.4 示例回答对照

同一道测试题，四组模型原文摘录如下（检索材料仅 RAG 两组可见）。

#### 例 1：失业与自我否定

> **提问**：三十五岁，深圳，做软件开发的，失业三个月，房租八千，信用卡欠了六万，住在隔断间里吃泡面，我觉得自己是个巨大的失败者。  
> **当次检索**：《大般涅槃经（南本）》《妙法莲华经》；公案「肉边菜」

**Base-Closed**：列 1–6 点「正视现实 / 修心养性 / 学习佛法…」，像建议清单，没有具体经文出处。

**Base-RAG**：开场「根据您所提供的材料…」，把穷子喻、纯陀供佛写成阅读理解，结尾「综上所述」。

**LoRA-Closed**（305 字，节选）：

> 隔断间的墙很薄，泡面的味道很呛，但这只是你此刻的境，并非你的本性。……《大智度论》里讲，若人因贫贱而妄自轻毁，那是「失坏正法」，是「自欺」。……今晚，把泡面汤倒掉，认真洗个碗，给自己煮一碗热粥。

**LoRA-RAG**（310 字）：

> 施主，三十五岁在深圳，失业、欠债、住隔断间，这确实是当下最沉重的枷锁。但请看清，你觉得自己是「失败者」，这念头本身才是最大的敌人。《大般涅槃经》里说「我等从今无主、无亲、无救、无护、无归、无趣」，这并非绝境，而是提醒你，此刻你正独自面对生死大关，这份承担本身就是一种修行。慧能大师在猎人队中十五年，身处险境却只吃「肉边菜」，并非消极逃避，而是在无法自择的环境里，守住自己那一点清净心。……今晚，别再吃泡面了，去煮一碗热汤，认真吃下去。吃饱了，睡一觉，明天再想办法。

#### 例 2：裁员后打坐心慌

> **提问**：我今年二十七，在南京做程序员，刚被裁员。在家打坐，念经时心里全是失业的恐惧，嘴巴机械地动，脑子却在计算存款还能撑多久。那种绝望感让我想自杀，心里好黑，静不下来。  
> **当次检索**：《摩诃止观》《大智度论》；公案「干屎橛」

**Base-Closed**：转向观音、《心经》，偏离当次检索与馆藏设定。

**Base-RAG**：617 字，反复堆砌「无法无…」古文，半句截断，无法落地。

**LoRA-Closed**（节选）：

> 念经时嘴在动，心却在算账，这并非你业障重，而是恐惧太真。……今晚别打坐太久，只坐十五分钟。当恐惧念头升起，不迎不拒，认出它，然后轻轻说「我在」。

**LoRA-RAG**（289 字）：

> 心里那团黑，是恐惧在作祟。你怕的不是失业，是怕「我」这个身份没了。《大智度论》里讲，菩萨知一切法如幻，能诳人心，是中无实，以是故不怖畏。……云门禅师被问如何是佛，答曰「干屎橛」。……今晚别算账，也别逼自己静心。去厨房烧壶水，听水沸声，觉知水温，只此一事，便是修行。

### 5.5 结论

**RAG 管引文精准与广度，LoRA 管禅师白话口吻与去阅读理解腔。** 二者缺一不可：闭卷 LoRA 的引文匹配仅 42.6%；裸 RAG 的元话语泄漏达 27%。最终 **LoRA-RAG** 在 100 题上达到引文匹配 **98.5%**、400 字达标 **98%**、元话语与套话开场 **0%**、公案化用 **75%**，相对早期 27B 闭卷基线，Top-5 金句复读从 **97%** 压到 **1%**。
