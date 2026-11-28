#!/usr/bin/env python3
"""基于 ms-swift 4.x + PEFT 对 DeepSeek-V2-Lite-Chat 进行 RAFT 混合 LoRA 微调。

特性：
1. 原生 DeepseekV2ForCausalLM (MLA + SharedExperts + 64 RoutedExperts 全挂载 LoRA, r=16, alpha=32)。
2. 仅对 assistant 回复 token 计算交叉熵 Loss（system/user 全部 mask 为 -100）。
3. 每 5 steps 记录 train_loss / lr / grad_norm / tok_per_sec / peak_gpu_mib；
   每 25 steps 计算总验证集 eval_loss，并单独拆解 eval_loss_openbook 与 eval_loss_closedbook，
   实时落盘 training_step_metrics.csv 与 TensorBoard 日志。
4. 训练结束后自动合并导出完整 bf16 模型供 vLLM 直接部署。
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits, start_resource_monitor
from utils.telemetry import StageTelemetry, query_gpu_memory_mib

import torch
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from peft import LoraConfig
import peft.utils.transformers_weight_conversion as _peft_twc
from swift import Swift

# transformers 5.x 在加载时已完成 DeepSeekMoE 专家融合，禁用 PEFT load_adapter 二次转换以避免签名冲突
_peft_twc.build_peft_weight_mapping = lambda *args, **kwargs: []


def load_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class ChatAssistantOnlyDataset(Dataset):
    """使用模型自带 chat_template 编码，仅对最后一轮 assistant 回复计算 Loss。"""

    def __init__(self, rows: List[dict], tokenizer: Any, max_length: int = 2048) -> None:
        self.samples: List[Dict[str, Any]] = []
        for r in rows:
            msgs = r["messages"]
            prompt_msgs = msgs[:-1]
            full_txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_txt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_ids = list(tokenizer.encode(full_txt, add_special_tokens=False))
            prompt_ids = list(tokenizer.encode(prompt_txt, add_special_tokens=False))

            if len(full_ids) > max_length:
                # 优先从过长材料中部裁剪，保证末尾提问与完整 assistant 回复不截断
                ans_ids = full_ids[len(prompt_ids) :]
                keep_prompt = max(128, max_length - len(ans_ids))
                prompt_ids = prompt_ids[: keep_prompt // 2] + prompt_ids[-(keep_prompt - keep_prompt // 2) :]
                full_ids = prompt_ids + ans_ids
                full_ids = full_ids[:max_length]

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            labels = labels[: len(full_ids)]
            if all(x == -100 for x in labels):
                continue
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "labels": labels,
                    "raft": r.get("raft", "open"),
                    "n_tokens": len(full_ids),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "input_ids": s["input_ids"],
            "labels": s["labels"],
        }


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@torch.no_grad()
def evaluate_subset_loss(model: Any, dataset: Dataset, collator: PadCollator, batch_size: int = 1) -> float:
    if len(dataset) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(dataset), batch_size):
        batch_items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collator(batch_items)
        n_valid = int((batch["labels"] != -100).sum().item())
        if n_valid == 0:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.detach().cpu()) * n_valid
        total_tokens += n_valid
    if was_training:
        model.train()
    return round(total_loss / max(total_tokens, 1), 5)


class DetailedTelemetryCallback(TrainerCallback):
    """逐 5 steps 写训练指标、逐 25 steps 拆解开/闭卷 eval_loss 并同步 CSV 与 TensorBoard。"""

    CSV_FIELDS = [
        "step",
        "epoch",
        "train_loss",
        "eval_loss",
        "eval_loss_openbook",
        "eval_loss_closedbook",
        "learning_rate",
        "grad_norm",
        "tokens_per_sec",
        "gpu_max_mem_mib",
        "wall_time_sec",
    ]

    def __init__(
        self,
        csv_path: Path,
        tb_dir: Path,
        val_open_ds: Dataset,
        val_closed_ds: Dataset,
        collator: PadCollator,
        avg_tokens_per_step: float,
        gpu_ids: List[int],
    ) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(log_dir=str(tb_dir))
        self.val_open_ds = val_open_ds
        self.val_closed_ds = val_closed_ds
        self.collator = collator
        self.avg_tokens_per_step = avg_tokens_per_step
        self.gpu_ids = gpu_ids
        self.t_start = time.perf_counter()
        self.t_last_log = self.t_start
        self.step_last_log = 0
        self.rows_by_step: Dict[int, Dict[str, Any]] = {}
        self.peak_mib = 0
        self._flush_csv()

    def _query_peak_mib(self) -> int:
        info = query_gpu_memory_mib(self.gpu_ids)
        cur = max([v for k, v in info.items() if k.endswith("_mem_mib")] + [0])
        if torch.cuda.is_available():
            for d in range(torch.cuda.device_count()):
                cur = max(cur, int(torch.cuda.max_memory_reserved(d) / (1024 * 1024)))
        self.peak_mib = max(self.peak_mib, cur)
        return self.peak_mib

    def _flush_csv(self) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            writer.writeheader()
            for step in sorted(self.rows_by_step.keys()):
                writer.writerow({k: self.rows_by_step[step].get(k, "") for k in self.CSV_FIELDS})

    def on_log(self, args: Any, state: Any, control: Any, logs: Dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        step = int(state.global_step)
        now = time.perf_counter()
        wall = round(now - self.t_start, 2)
        peak = self._query_peak_mib()
        rec = self.rows_by_step.setdefault(step, {"step": step})
        if "epoch" in logs:
            rec["epoch"] = round(float(logs["epoch"]), 4)
        rec["gpu_max_mem_mib"] = peak
        rec["wall_time_sec"] = wall

        if "loss" in logs:
            dt = max(now - self.t_last_log, 1e-3)
            dsteps = max(step - self.step_last_log, 1)
            tps = round((dsteps * self.avg_tokens_per_step) / dt, 1)
            self.t_last_log = now
            self.step_last_log = step
            rec["train_loss"] = round(float(logs["loss"]), 5)
            rec["learning_rate"] = f"{float(logs.get('learning_rate', 0.0)):.3e}"
            if "grad_norm" in logs and logs["grad_norm"] is not None:
                gn = float(logs["grad_norm"])
                rec["grad_norm"] = round(gn, 4) if math.isfinite(gn) else ""
            rec["tokens_per_sec"] = tps
            self.tb.add_scalar("train/loss", rec["train_loss"], step)
            self.tb.add_scalar("train/lr", float(logs.get("learning_rate", 0.0)), step)
            self.tb.add_scalar("perf/tokens_per_sec", tps, step)

        if "eval_loss" in logs:
            rec["eval_loss"] = round(float(logs["eval_loss"]), 5)
            model = kwargs.get("model")
            if model is not None:
                open_l = evaluate_subset_loss(model, self.val_open_ds, self.collator)
                closed_l = evaluate_subset_loss(model, self.val_closed_ds, self.collator)
                rec["eval_loss_openbook"] = open_l
                rec["eval_loss_closedbook"] = closed_l
                self.tb.add_scalar("eval/loss_openbook", open_l, step)
                self.tb.add_scalar("eval/loss_closedbook", closed_l, step)
                print(
                    f"[eval@{step}] eval_loss={rec['eval_loss']:.4f} open={open_l:.4f} closed={closed_l:.4f}",
                    flush=True,
                )
            self.tb.add_scalar("eval/loss", rec["eval_loss"], step)

        self.tb.flush()
        self._flush_csv()

    def close(self) -> None:
        self.tb.close()


def build_swift_lora_model(model_path: str, r: int = 16, alpha: int = 32) -> Any:
    print(f"[model] loading native DeepseekV2ForCausalLM from {model_path}", flush=True)
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=False,
        local_files_only=offline,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    linear_full_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and "lm_head" not in name
        and not name.endswith(".mlp.gate")
    ]
    total_vram_gib = 0.0
    if torch.cuda.is_available():
        total_vram_gib = sum(
            torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())
        ) / (1024**3)
    use_routed_experts = total_vram_gib >= 50.0
    target_params = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] if use_routed_experts else []
    print(
        f"[lora] total_visible_vram={total_vram_gib:.1f}GiB -> routed_experts_lora={use_routed_experts}",
        flush=True,
    )

    lora_kwargs: Dict[str, Any] = {
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": linear_full_names,
        "task_type": "CAUSAL_LM",
    }
    if target_params:
        lora_kwargs["target_parameters"] = target_params
    lora_cfg = LoraConfig(**lora_kwargs)
    model = Swift.prepare_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="DeepSeek-V2-Lite-Chat 模型路径")
    parser.add_argument("--train_file", type=Path, default=PROJECT_ROOT / "outputs" / "synth" / "train.jsonl")
    parser.add_argument("--val_file", type=Path, default=PROJECT_ROOT / "outputs" / "synth" / "val.jsonl")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "lora_checkpoints")
    parser.add_argument("--merged_dir", type=Path, default=PROJECT_ROOT / "outputs" / "merged_model")
    parser.add_argument("--telemetry_dir", type=Path, default=PROJECT_ROOT / "outputs" / "telemetry")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=2816)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    args = parser.parse_args()

    apply_cpu_thread_limits(16)
    raw_gpus = os.environ.get("CUDA_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [int(x) for x in raw_gpus.split(",") if x.strip().isdigit()]
    monitor = start_resource_monitor(str(args.output_dir), "buddhist_lora_deepseek_v2_lite", monitor_gpu_ids=gpu_ids or None)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.telemetry_dir.mkdir(parents=True, exist_ok=True)

    try:
        with StageTelemetry("stage4_lora_train", "DeepSeek-V2-Lite ms-swift LoRA微调", args.telemetry_dir, gpu_ids or None) as tel:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1"
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_path, trust_remote_code=True, local_files_only=offline
            )
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

            train_rows = load_jsonl(args.train_file)
            val_rows = load_jsonl(args.val_file)
            train_ds = ChatAssistantOnlyDataset(train_rows, tokenizer, max_length=args.max_length)
            val_ds = ChatAssistantOnlyDataset(val_rows, tokenizer, max_length=args.max_length)
            val_open_ds = ChatAssistantOnlyDataset(
                [r for r in val_rows if r.get("raft") == "open"], tokenizer, max_length=args.max_length
            )
            val_closed_ds = ChatAssistantOnlyDataset(
                [r for r in val_rows if r.get("raft") == "closed"], tokenizer, max_length=args.max_length
            )

            mean_tok = sum(s["n_tokens"] for s in train_ds.samples) / max(len(train_ds), 1)
            eff_bs = args.per_device_batch_size * args.grad_accum
            avg_tokens_per_step = mean_tok * eff_bs
            total_train_tokens = int(sum(s["n_tokens"] for s in train_ds.samples) * args.epochs)
            print(
                f"[data] train={len(train_ds)} val={len(val_ds)} (open={len(val_open_ds)}, closed={len(val_closed_ds)}) mean_tok={mean_tok:.0f}",
                flush=True,
            )

            model = build_swift_lora_model(args.model_path, r=args.lora_r, alpha=args.lora_alpha)
            collator = PadCollator(pad_token_id=int(tokenizer.pad_token_id))
            cb = DetailedTelemetryCallback(
                csv_path=args.telemetry_dir / "training_step_metrics.csv",
                tb_dir=args.output_dir / "tensorboard",
                val_open_ds=val_open_ds,
                val_closed_ds=val_closed_ds,
                collator=collator,
                avg_tokens_per_step=avg_tokens_per_step,
                gpu_ids=gpu_ids,
            )

            train_args = TrainingArguments(
                output_dir=str(args.output_dir),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.per_device_batch_size,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                lr_scheduler_type="cosine",
                warmup_ratio=0.05,
                weight_decay=0.01,
                bf16=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=5,
                eval_strategy="steps",
                eval_steps=25,
                save_strategy="steps",
                save_steps=100,
                save_total_limit=2,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                dataloader_num_workers=4,
                remove_unused_columns=False,
                report_to=[],
                seed=42,
            )

            trainer = Trainer(
                model=model,
                args=train_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                data_collator=collator,
                callbacks=[cb],
            )

            # 训练前初始验证 Loss（step=0 基线点，使收敛曲线更完整）
            init_eval = trainer.evaluate()
            print("[init_eval]", init_eval, flush=True)

            trainer.train()
            final_eval = trainer.evaluate()
            print("[final_eval]", final_eval, flush=True)
            cb.close()

            best_adapter_dir = args.output_dir / "best_lora_adapter"
            model.save_pretrained(str(best_adapter_dir))
            tokenizer.save_pretrained(str(best_adapter_dir))
            print(f"[save] saved best LoRA adapter to {best_adapter_dir}", flush=True)

            # 合并导出完整 bf16 模型供 vLLM 直接高速部署
            print(f"[merge] merging LoRA into base model -> {args.merged_dir}", flush=True)
            args.merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model = model.merge_and_unload()
            merged_model.config.use_cache = True
            merged_model.save_pretrained(str(args.merged_dir), safe_serialization=True, max_shard_size="5GB")
            tokenizer.save_pretrained(str(args.merged_dir))
            # 复制原始生成配置（跳过旧版 modeling_deepseek.py 以免 vLLM 误调旧代码）
            for fname in ["generation_config.json"]:
                src = Path(args.model_path) / fname
                if src.exists():
                    shutil.copy2(src, args.merged_dir / fname)

            tel.update(
                items=int(len(train_ds) * args.epochs),
                tokens=total_train_tokens,
                best_eval_loss=round(float(final_eval.get("eval_loss", 0.0)), 5),
                merged_model_dir=str(args.merged_dir),
            )

            del trainer, merged_model, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
