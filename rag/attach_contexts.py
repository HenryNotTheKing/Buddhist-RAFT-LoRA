#!/usr/bin/env python3
"""从零为全部 3,100 条提问挂载 15 部经论的均衡检索上下文，并去除提问句首的机械年龄模板。"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits, start_resource_monitor
from utils.telemetry import StageTelemetry

from rag.paths import EXPOSURE_PATH, QUESTION_DIR, QUESTIONS_SPLIT, TELEMETRY_DIR
from rag.retriever import HybridRetriever

OUT_PATH = QUESTION_DIR / "questions_with_context.jsonl"


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def de_template_question(qid: str, q: str) -> str:
    """去除部分句首机械的‘二十八岁，贵阳，’报户口式标签（保留约 30% 原样，70% 自然省去句首孤立年龄词），不改语义情节。"""
    rng = random.Random("detmpl-" + qid)
    if rng.random() < 0.30:
        return q
    cleaned = re.sub(
        r"^(?:师父[，,]?\s*)?(?:我今年|今年|才|我)?[一二三四五六七八九十\d]{2,3}岁了?[，,、]\s*",
        "",
        q,
    )
    if len(cleaned) >= 22:
        return cleaned[0].upper() + cleaned[1:] if cleaned else q
    return q


def main() -> None:
    apply_cpu_thread_limits(16)
    monitor = start_resource_monitor(str(QUESTION_DIR), "buddhist_attach_15sutras")
    try:
        if EXPOSURE_PATH.exists():
            EXPOSURE_PATH.unlink()

        rows = load_jsonl(QUESTIONS_SPLIT)
        order = {"train": 0, "val": 1, "test": 2}
        rows.sort(key=lambda r: (order.get(r["split"], 9), r["qid"]))

        retriever = HybridRetriever(device="cuda:0", load_reranker=True)
        tmp_path = OUT_PATH.with_suffix(".fresh.jsonl")
        infer_times = []
        synth_sutra_hits = Counter()
        synth_work_hits = Counter()
        koan_hits = Counter()

        with StageTelemetry("stage2b_attach_3100", "3100条提问15部经论检索挂载", TELEMETRY_DIR) as tel:
            with tmp_path.open("w", encoding="utf-8") as f:
                for i, row in enumerate(rows, 1):
                    q_text = de_template_question(row["qid"], row["question"])
                    mode = "infer" if row["split"] == "test" else "synth"
                    t0 = time.perf_counter()
                    hit = retriever.search(q_text, mode=mode)
                    elapsed = (time.perf_counter() - t0) * 1000
                    if mode == "infer":
                        infer_times.append(hit["timing_ms"])
                    else:
                        for pos in hit["positives"]:
                            synth_sutra_hits[pos["sutra_name"]] += 1
                            synth_work_hits[pos["work_name"]] += 1
                        koan_hits[hit["koan"]["koan_id"]] += 1

                    out_row = dict(row)
                    out_row["question"] = q_text
                    out_row["retrieval_mode"] = mode
                    out_row["positives"] = hit["positives"]
                    out_row["distractor"] = hit["distractor"]
                    out_row["koan"] = hit["koan"]
                    out_row["retrieval_ms"] = round(elapsed, 2)
                    f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    if i % 100 == 0 or i == len(rows):
                        print(f"[attach] {i}/{len(rows)} ({row['split']}) last={elapsed:.0f}ms", flush=True)

            tmp_path.replace(OUT_PATH)
            retriever.save_exposure()
            tel.update(
                items=len(rows),
                n_works_covered=len(synth_work_hits),
                n_sutras_covered=len(synth_sutra_hits),
                n_koans_covered=len(koan_hits),
            )

        print("[attach] synth work distribution (14 works):", dict(synth_work_hits.most_common()), flush=True)
        print("[attach] synth sutra distribution (15 sutras):", dict(synth_sutra_hits.most_common()), flush=True)
        print(f"[attach] unique koans used: {len(koan_hits)}/105, top5={koan_hits.most_common(5)}", flush=True)

        if infer_times:
            def col(name):
                vals = [t[name] for t in infer_times]
                return {
                    "p50": percentile(vals, 50),
                    "p95": percentile(vals, 95),
                    "p99": percentile(vals, 99),
                }

            benchmark = {
                "n_corpus_children": len(retriever.children),
                "n_corpus_parents": len(retriever.parents),
                "n_sutras": 15,
                "n_infer_queries": len(infer_times),
                "embed_ms": col("embed_ms"),
                "bm25_ms": col("bm25_ms"),
                "rrf_ms": col("rrf_ms"),
                "rerank_ms": col("rerank_ms"),
                "e2e_ms": col("e2e_ms"),
                "reranker": "Qwen3-Reranker-0.6B",
                "synth_work_distribution": dict(synth_work_hits.most_common()),
                "synth_sutra_distribution": dict(synth_sutra_hits.most_common()),
            }
            TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
            (TELEMETRY_DIR / "rag_latency_benchmark.json").write_text(
                json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps(benchmark, ensure_ascii=False), flush=True)
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
