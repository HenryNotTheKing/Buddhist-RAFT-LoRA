"""Shared paths and model identifiers for the Buddhist RAG + RAFT pipeline."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs"))

CORPUS_DIR = OUTPUT_DIR / "corpus"
INDEX_DIR = OUTPUT_DIR / "index"
QUESTION_DIR = OUTPUT_DIR / "questions"
SYNTH_DIR = OUTPUT_DIR / "synth"
TELEMETRY_DIR = OUTPUT_DIR / "telemetry"

# 模型路径或 HuggingFace Repo ID（可通过环境变量覆盖为本地权重目录）
EMBED_MODEL = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-4B")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B")
TEACHER_SERVED = os.environ.get("TEACHER_MODEL", "Qwen/Qwen3.8-27B")

CHILDREN_PATH = CORPUS_DIR / "children.jsonl"
PARENTS_PATH = CORPUS_DIR / "parents.jsonl"
KOANS_PATH = CORPUS_DIR / "koans.jsonl"
CARDS_PATH = CORPUS_DIR / "contextual_cards.jsonl"
QUESTIONS_RAW = QUESTION_DIR / "questions_raw.jsonl"
QUESTIONS_SPLIT = QUESTION_DIR / "questions_split.jsonl"
EXPOSURE_PATH = INDEX_DIR / "exposure_counts.json"
