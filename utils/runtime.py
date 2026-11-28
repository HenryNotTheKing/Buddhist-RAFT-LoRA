"""Runtime helpers for CPU thread limits and optional server resource monitoring."""

from __future__ import annotations

import os
from typing import Any, List, Optional


def apply_cpu_thread_limits(default_workers: int = 16) -> int:
    """Cap per-process CPU threads; delegates to server_resources if available on PYTHONPATH."""
    workers = min(int(os.environ.get("NUM_WORKERS", str(default_workers))), 32)
    try:
        from server_resources import apply_cpu_thread_limits as _srv_limits  # type: ignore

        _srv_limits(workers)
        return workers
    except ImportError:
        pass

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    ):
        if var == "TOKENIZERS_PARALLELISM":
            os.environ.setdefault(var, "false")
        else:
            os.environ.setdefault(var, str(workers))
    try:
        import torch

        torch.set_num_threads(workers)
    except Exception:
        pass
    return workers


def start_resource_monitor(
    output_dir: str,
    tag: str,
    monitor_gpu_ids: Optional[List[int]] = None,
    **kwargs: Any,
) -> Any:
    """Start optional server resource monitor if server_resources is available on PYTHONPATH."""
    try:
        from server_resources import start_resource_monitor as _srv_mon  # type: ignore

        if monitor_gpu_ids is None:
            raw = os.environ.get("CUDA_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
            parsed = [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]
            monitor_gpu_ids = parsed or None
        return _srv_mon(output_dir, tag, monitor_gpu_ids=monitor_gpu_ids, **kwargs)
    except ImportError:
        return None
