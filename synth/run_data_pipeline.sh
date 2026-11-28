#!/usr/bin/env bash
# 15 部经论 RAG + RAFT 混合微调数据集全流程构建脚本
# 运行前请填写下方模型本地路径（或保留 HuggingFace 模型名）
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ==================== 请填写实际模型路径 ====================
export TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-}"     # 例如: /path/to/Qwen3.8-27B
export EMBED_MODEL="${EMBED_MODEL:-}"                   # 例如: /path/to/Qwen3-Embedding-4B
export RERANK_MODEL="${RERANK_MODEL:-}"                 # 例如: /path/to/Qwen3-Reranker-0.6B
# ==========================================================

if [[ -z "${TEACHER_MODEL_PATH}" || -z "${EMBED_MODEL}" || -z "${RERANK_MODEL}" ]]; then
    echo "请先在脚本或环境变量中指定 TEACHER_MODEL_PATH、EMBED_MODEL 与 RERANK_MODEL 的路径。" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NUM_WORKERS="${NUM_WORKERS:-16}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

SERVED_NAME="Qwen/Qwen3.8-27B"
PORT="${PORT:-18905}"
SYNTH_DIR="${PROJECT_ROOT}/outputs/synth"
mkdir -p "${SYNTH_DIR}"

VLLM_PID=""
stop_vllm() {
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        pkill -TERM -P "${VLLM_PID}" 2>/dev/null || true
        kill -TERM "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
    VLLM_PID=""
}
trap stop_vllm EXIT INT TERM

start_vllm() {
    local log_file="$1"
    uv run vllm serve "${TEACHER_MODEL_PATH}" \
        --host 127.0.0.1 \
        --port "${PORT}" \
        --tensor-parallel-size 2 \
        --dtype bfloat16 \
        --language-model-only \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.85 \
        --max-num-seqs 32 \
        --default-chat-template-kwargs '{"enable_thinking": false}' \
        --served-model-name "${SERVED_NAME}" \
        > "${log_file}" 2>&1 &
    VLLM_PID=$!
    for _ in $(seq 1 180); do
        if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
            return 0
        fi
        sleep 2
    done
    echo "[error] vLLM startup timeout" >&2
    exit 1
}

echo "=== [1/6] 清洗 CBETA 15 部经论并构建父子双层切片与公案池 ==="
uv run python -u "${PROJECT_ROOT}/rag/build_corpus.py"

echo "=== [2/6] 生成切片白话义理卡与 12 类生活场景原始提问池 ==="
start_vllm "${SYNTH_DIR}/vllm_cards_questions.log"
uv run python -u "${PROJECT_ROOT}/rag/contextual_and_questions.py" \
    --api_url "http://127.0.0.1:${PORT}/v1/chat/completions" \
    --model "${SERVED_NAME}" \
    --concurrency 24 \
    --per_scene 32
stop_vllm

echo "=== [3/6] 构建混合向量/BM25 索引并对提问池做 0.85 分层轮转去重 ==="
uv run python -u "${PROJECT_ROOT}/rag/build_index.py"

echo "=== [4/6] 为 3,100 条提问挂载跨经双正例 + 干扰项 + 公案上下文 ==="
uv run python -u "${PROJECT_ROOT}/rag/attach_contexts.py"

echo "=== [5/6] 受控合成 3,000 条 RAFT 混合样本（75% 开卷 + 25% 闭卷） ==="
start_vllm "${SYNTH_DIR}/vllm_raft_synth.log"
uv run python -u "${PROJECT_ROOT}/synth/synthesize_dataset.py" \
    --api_url "http://127.0.0.1:${PORT}/v1/chat/completions" \
    --model "${SERVED_NAME}" \
    --splits "train,val" \
    --limit 4000 \
    --concurrency 16 \
    --out "${SYNTH_DIR}/raft_3000.jsonl" \
    --stats "${SYNTH_DIR}/synthesis_verifier_stats.json"
stop_vllm

echo "=== [6/6] 导出 train.jsonl / val.jsonl / test_100.jsonl ==="
uv run python -u "${PROJECT_ROOT}/synth/export_splits.py"
