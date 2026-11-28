#!/usr/bin/env python3
"""Unified experiment telemetry logger for stage timings, throughput, GPU peak memory, and CSV/JSON export."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_TELEMETRY_DIR = Path(__file__).resolve().parents[1] / "outputs" / "telemetry"


def query_gpu_memory_mib(gpu_ids: Optional[List[int]] = None) -> Dict[str, int]:
    """Query current memory.used [MiB] via nvidia-smi for specified GPUs."""
    if gpu_ids is None:
        raw = os.environ.get("CUDA_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        gpu_ids = [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]
    if not gpu_ids:
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        res: Dict[str, int] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                idx = int(parts[0])
                if idx in gpu_ids:
                    res[f"gpu{idx}_mem_mib"] = int(parts[1])
                    res[f"gpu{idx}_util_pct"] = int(parts[2])
        return res
    except Exception:
        return {}


class StageTelemetry:
    """Context manager that records wall time, throughput, and peak GPU memory into stage_timings.{json,csv}."""

    def __init__(
        self,
        stage_id: str,
        stage_name: str,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
        gpu_ids: Optional[List[int]] = None,
    ) -> None:
        self.stage_id = stage_id
        self.stage_name = stage_name
        self.telemetry_dir = Path(telemetry_dir)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_ids = gpu_ids
        self.t0 = 0.0
        self.start_iso = ""
        self.peak_gpu_mib = 0
        self.items_processed = 0
        self.tokens_processed = 0
        self.extra: Dict[str, Any] = {}

    def sample_gpu_peak(self) -> None:
        info = query_gpu_memory_mib(self.gpu_ids)
        for k, v in info.items():
            if k.endswith("_mem_mib") and v > self.peak_gpu_mib:
                self.peak_gpu_mib = v
        try:
            import torch

            if torch.cuda.is_available():
                for dev in range(torch.cuda.device_count()):
                    alloc_mib = int(torch.cuda.max_memory_reserved(dev) / (1024 * 1024))
                    if alloc_mib > self.peak_gpu_mib:
                        self.peak_gpu_mib = alloc_mib
        except Exception:
            pass

    def update(
        self,
        items: Optional[int] = None,
        tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if items is not None:
            self.items_processed = items
        if tokens is not None:
            self.tokens_processed = tokens
        self.extra.update(kwargs)
        self.sample_gpu_peak()

    def __enter__(self) -> "StageTelemetry":
        self.t0 = time.perf_counter()
        self.start_iso = dt.datetime.now().isoformat(timespec="seconds")
        self.sample_gpu_peak()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        wall_sec = time.perf_counter() - self.t0
        end_iso = dt.datetime.now().isoformat(timespec="seconds")
        self.sample_gpu_peak()

        record: Dict[str, Any] = {
            "stage_id": self.stage_id,
            "stage_name": self.stage_name,
            "status": "failed" if exc_type is not None else "completed",
            "start_time": self.start_iso,
            "end_time": end_iso,
            "wall_sec": round(wall_sec, 3),
            "wall_min": round(wall_sec / 60.0, 2),
            "items_processed": self.items_processed,
            "avg_sec_per_item": round(wall_sec / self.items_processed, 4) if self.items_processed > 0 else 0.0,
            "items_per_sec": round(self.items_processed / wall_sec, 3) if wall_sec > 0 and self.items_processed > 0 else 0.0,
            "tokens_processed": self.tokens_processed,
            "tokens_per_sec": round(self.tokens_processed / wall_sec, 1) if wall_sec > 0 and self.tokens_processed > 0 else 0.0,
            "peak_gpu_mem_mib": self.peak_gpu_mib,
            "extra": self.extra,
        }
        upsert_stage_record(record, self.telemetry_dir)


def upsert_stage_record(record: Dict[str, Any], telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> None:
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    json_path = telemetry_dir / "stage_timings.json"
    csv_path = telemetry_dir / "stage_timings.csv"

    stages: List[Dict[str, Any]] = []
    if json_path.exists():
        try:
            stages = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            stages = []

    replaced = False
    for idx, existing in enumerate(stages):
        if existing.get("stage_id") == record["stage_id"]:
            stages[idx] = record
            replaced = True
            break
    if not replaced:
        stages.append(record)

    json_path.write_text(json.dumps(stages, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_fields = [
        "stage_id",
        "stage_name",
        "status",
        "start_time",
        "end_time",
        "wall_sec",
        "wall_min",
        "items_processed",
        "avg_sec_per_item",
        "items_per_sec",
        "tokens_processed",
        "tokens_per_sec",
        "peak_gpu_mem_mib",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in stages:
            writer.writerow({k: row.get(k, "") for k in csv_fields})
