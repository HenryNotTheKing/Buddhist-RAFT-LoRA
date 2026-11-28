#!/usr/bin/env python3
"""编码经论/公案，对 12 类原始提问做分层去重，切出 2850/150/100。"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits, start_resource_monitor

from rag.paths import EMBED_MODEL, INDEX_DIR, QUESTION_DIR, QUESTIONS_RAW, QUESTIONS_SPLIT, TELEMETRY_DIR
from rag.retriever import QUERY_INSTRUCT, build_embeddings, last_token_pool

TARGET = 3100
N_TEST = 100
N_VAL = 150
SIM_THRESHOLD = 0.85


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def encode_questions(questions, device="cuda:0", batch_size=16):
    import os
    import torch
    from transformers import AutoModel, AutoTokenizer

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL, padding_side="left", local_files_only=offline)
    model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.bfloat16, local_files_only=offline).to(device)
    model.eval()
    outs = []
    texts = [q["question"] for q in questions]
    for i in range(0, len(texts), batch_size):
        batch_txt = [f"Instruct: {QUERY_INSTRUCT}\nQuery:{t}" for t in texts[i : i + batch_size]]
        batch = tok(batch_txt, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            emb = last_token_pool(hidden, batch["attention_mask"])
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        outs.append(emb.float().cpu().numpy())
        print(f"[q-embed] {min(i+batch_size, len(texts))}/{len(texts)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def stratified_dedup(rows, embs, threshold=SIM_THRESHOLD, target=TARGET):
    """按主题轮转保留，避免某一类在去重后被挤掉。"""
    by_theme = defaultdict(list)
    for i, row in enumerate(rows):
        by_theme[row["theme"]].append(i)
    rng = random.Random(42)
    for idxs in by_theme.values():
        rng.shuffle(idxs)
    themes = list(by_theme)
    ptr = {t: 0 for t in themes}
    kept = []
    kept_mat = None
    progressed = True
    while len(kept) < target and progressed:
        progressed = False
        for theme in themes:
            while ptr[theme] < len(by_theme[theme]):
                idx = by_theme[theme][ptr[theme]]
                ptr[theme] += 1
                vec = embs[idx]
                if kept_mat is not None:
                    sims = kept_mat @ vec
                    if float(sims.max()) >= threshold:
                        continue
                kept.append(idx)
                kept_mat = embs[kept]
                progressed = True
                break
            if len(kept) >= target:
                break
    return kept


def split_sets(rows):
    by_theme = defaultdict(list)
    for row in rows:
        by_theme[row["theme"]].append(row)
    rng = random.Random(42)
    test, val, train = [], [], []
    n = len(rows)
    for items in by_theme.values():
        rng.shuffle(items)
        n_test = max(1, round(len(items) * N_TEST / n))
        n_val = max(1, round(len(items) * N_VAL / n))
        if n_test + n_val >= len(items):
            n_test = 1
            n_val = 1
        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])

    def move(src, dst, n_move):
        while n_move > 0 and src:
            dst.append(src.pop())
            n_move -= 1

    if len(test) > N_TEST:
        move(test, train, len(test) - N_TEST)
    elif len(test) < N_TEST:
        move(train, test, N_TEST - len(test))
    if len(val) > N_VAL:
        move(val, train, len(val) - N_VAL)
    elif len(val) < N_VAL:
        move(train, val, N_VAL - len(val))
    for row in test:
        row["split"] = "test"
    for row in val:
        row["split"] = "val"
    for row in train:
        row["split"] = "train"
    return train, val, test


def main() -> None:
    apply_cpu_thread_limits(16)
    monitor = start_resource_monitor(str(INDEX_DIR), "buddhist_build_index")
    try:
        if (INDEX_DIR / "child_embeddings.npy").exists() and (INDEX_DIR / "koan_embeddings.npy").exists():
            print("[1/3] corpus embeddings exist, skip", flush=True)
        else:
            print("[1/3] encode corpus", flush=True)
            build_embeddings(device="cuda:0", batch_size=8)
        raw = load_jsonl(QUESTIONS_RAW)
        if not raw:
            raise RuntimeError(f"没有原始提问: {QUESTIONS_RAW}")
        # 同一场景里模型偶尔复述，先按原文字去重
        uniq = []
        seen = set()
        for row in raw:
            q = row["question"].strip()
            if q in seen:
                continue
            seen.add(q)
            row["question"] = q
            uniq.append(row)
        print(f"[2/3] raw {len(raw)} unique {len(uniq)}", flush=True)
        embs = encode_questions(uniq)
        kept_idx = stratified_dedup(uniq, embs)
        kept = [uniq[i] for i in kept_idx]
        train, val, test = split_sets(kept)
        QUESTION_DIR.mkdir(parents=True, exist_ok=True)
        all_rows = train + val + test
        with QUESTIONS_SPLIT.open("w", encoding="utf-8") as f:
            for i, row in enumerate(all_rows, 1):
                row["qid"] = f"Q{i:04d}"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        from collections import Counter

        stats = {
            "raw": len(raw),
            "unique_text": len(uniq),
            "kept_after_sim_dedup": len(kept),
            "threshold": SIM_THRESHOLD,
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "by_theme": dict(Counter(r["theme"] for r in all_rows)),
            "by_theme_split": {
                split: dict(Counter(r["theme"] for r in rows))
                for split, rows in (("train", train), ("val", val), ("test", test))
            },
        }
        (QUESTION_DIR / "question_pool_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
