#!/usr/bin/env python3
"""将合成完毕的 RAFT 样本按预定划分导出为标准 train.jsonl / val.jsonl / test_100.jsonl。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from rag.paths import QUESTION_DIR, SYNTH_DIR


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    raft_file = SYNTH_DIR / "raft_3000.jsonl"
    ctx_file = QUESTION_DIR / "questions_with_context.jsonl"

    rows = load_jsonl(raft_file)
    ctx_rows = load_jsonl(ctx_file)

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in ctx_rows if r["split"] == "test"]

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    for fname, subset in [
        ("train.jsonl", train_rows),
        ("val.jsonl", val_rows),
        ("test_100.jsonl", test_rows),
    ]:
        with (SYNTH_DIR / fname).open("w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    sutra_cnt = Counter(p["sutra_name"] for r in rows for p in r.get("positives", []))
    print(
        f"[export] train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} sutras={len(sutra_cnt)}",
        flush=True,
    )
    print("[export] sutra coverage:", dict(sutra_cnt.most_common()), flush=True)


if __name__ == "__main__":
    main()
