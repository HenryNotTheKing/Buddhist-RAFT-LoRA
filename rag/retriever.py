#!/usr/bin/env python3
"""15 部大乘经论父子切片混合检索：Qwen3-Embedding-4B + BM25 + RRF + Qwen3-Reranker-0.6B。

离线造数 mode=synth 启用跨经约束（含南北本涅槃同源去重）、切片+经书+公案三级频次惩罚与干扰项。
在线推理 mode=infer 只做单次回答内的跨经去重。
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits

from rag.paths import (
    CARDS_PATH,
    CHILDREN_PATH,
    EMBED_MODEL,
    EXPOSURE_PATH,
    INDEX_DIR,
    KOANS_PATH,
    PARENTS_PATH,
    RERANK_MODEL,
)

RRF_K = 60
QUERY_INSTRUCT = "给定施主的现代生活烦恼或修行疑问，检索最契合的大乘佛典与禅观经论片段"


def last_token_pool(hidden, attention_mask):
    import torch

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class HybridRetriever:
    def __init__(self, device: str = "cuda:0", load_reranker: bool = True) -> None:
        import jieba
        from rank_bm25 import BM25Okapi

        apply_cpu_thread_limits(16)
        self.jieba = jieba
        self.children = load_jsonl(CHILDREN_PATH)
        self.parents = {p["parent_id"]: p for p in load_jsonl(PARENTS_PATH)}
        self.koans = load_jsonl(KOANS_PATH)
        self.cards = {c["chunk_id"]: c for c in load_jsonl(CARDS_PATH)} if CARDS_PATH.exists() else {}
        self.child_emb = np.load(INDEX_DIR / "child_embeddings.npy")
        self.koan_emb = np.load(INDEX_DIR / "koan_embeddings.npy")
        child_tokens = json.loads((INDEX_DIR / "child_bm25_tokens.json").read_text(encoding="utf-8"))
        koan_tokens = json.loads((INDEX_DIR / "koan_bm25_tokens.json").read_text(encoding="utf-8"))
        self.child_bm25 = BM25Okapi(child_tokens)
        self.koan_bm25 = BM25Okapi(koan_tokens)

        self.work_indices: Dict[str, np.ndarray] = {}
        tmp_work: Dict[str, List[int]] = {}
        for idx, ch in enumerate(self.children):
            w = ch.get("work_name") or ch["sutra_name"]
            tmp_work.setdefault(w, []).append(idx)
        for w, idxs in tmp_work.items():
            self.work_indices[w] = np.asarray(idxs, dtype=np.int32)

        self.exposure: Dict[str, int] = {}
        self.sutra_exposure: Dict[str, int] = {}
        self.work_exposure: Dict[str, int] = {}
        self.koan_exposure: Dict[str, int] = {}
        self.n_answers = 0
        if EXPOSURE_PATH.exists():
            saved = json.loads(EXPOSURE_PATH.read_text(encoding="utf-8"))
            self.n_answers = int(saved.get("__answers__", 0))
            self.sutra_exposure = dict(saved.get("__sutras__", {}))
            self.work_exposure = dict(saved.get("__works__", {}))
            self.koan_exposure = dict(saved.get("__koans__", {}))
            self.exposure = {
                k: int(v) for k, v in saved.items() if not k.startswith("__")
            }

        self.device = device
        self._embedder = None
        self._reranker = None
        self._load_reranker = bool(load_reranker and RERANK_MODEL)

    def seed_from_records(self, records: List[dict]) -> None:
        """从已合成的样本预热切片、经书与公案曝光计数，使后续造数自动向新增经论与低频公案均衡倾斜。"""
        for rec in records:
            self.n_answers += 1
            for pos in rec.get("positives") or []:
                cid = pos.get("chunk_id", "")
                sid = pos.get("sutra_id", "")
                if cid:
                    self.exposure[cid] = self.exposure.get(cid, 0) + 1
                if sid:
                    self.sutra_exposure[sid] = self.sutra_exposure.get(sid, 0) + 1
            kid = rec.get("koan_id") or (rec.get("koan") or {}).get("koan_id")
            if kid:
                self.koan_exposure[kid] = self.koan_exposure.get(kid, 0) + 1

    def _tok(self, text: str) -> List[str]:
        return [t for t in self.jieba.lcut(text) if t.strip() and t not in "，。、“”！？；："]

    def _model(self):
        if self._embedder is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            offline = os.environ.get("HF_HUB_OFFLINE") == "1"
            tok = AutoTokenizer.from_pretrained(EMBED_MODEL, padding_side="left", local_files_only=offline)
            model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.bfloat16, local_files_only=offline).to(self.device)
            model.eval()
            self._embedder = (tok, model)
        return self._embedder

    def encode_queries(self, texts: List[str]) -> np.ndarray:
        import torch

        tok, model = self._model()
        packed = [f"Instruct: {QUERY_INSTRUCT}\nQuery:{t}" for t in texts]
        batch = tok(packed, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            emb = last_token_pool(hidden, batch["attention_mask"])
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.float().cpu().numpy()

    def _rerank(self, query: str, idxs: List[int]) -> List[float]:
        if not idxs:
            return []
        if not self._load_reranker:
            q = self.encode_queries([query])[0]
            return [float(np.dot(q, self.child_emb[i])) for i in idxs]
        if self._reranker is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            offline = os.environ.get("HF_HUB_OFFLINE") == "1"
            tok = AutoTokenizer.from_pretrained(RERANK_MODEL, padding_side="left", local_files_only=offline)
            model = AutoModelForCausalLM.from_pretrained(
                RERANK_MODEL, dtype=torch.bfloat16, local_files_only=offline
            ).to(self.device)
            model.eval()
            prefix = (
                '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
                'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
                "<|im_start|>user\n"
            )
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            self._reranker = {
                "tok": tok,
                "model": model,
                "prefix": tok.encode(prefix, add_special_tokens=False),
                "suffix": tok.encode(suffix, add_special_tokens=False),
                "yes": tok.convert_tokens_to_ids("yes"),
                "no": tok.convert_tokens_to_ids("no"),
            }
        import torch

        rr = self._reranker
        instruct = "这段经论能否贴切地用来开解施主的这个具体烦恼或疑问"
        scores = []
        step = 12
        for start in range(0, len(idxs), step):
            part = idxs[start : start + step]
            ids = []
            for i in part:
                doc = self.children[i]["text_simp"][:800]
                body = f"<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {doc}"
                ele = rr["tok"].encode(body, add_special_tokens=False)
                ids.append(rr["prefix"] + ele[:1800] + rr["suffix"])
            batch = rr["tok"].pad({"input_ids": ids}, padding=True, return_tensors="pt")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.inference_mode():
                logits = rr["model"](**batch).logits[:, -1, :]
                yes = logits[:, rr["yes"]]
                no = logits[:, rr["no"]]
                prob = torch.softmax(torch.stack([no, yes], dim=1), dim=1)[:, 1]
            scores.extend(float(x) for x in prob.float().cpu())
        return scores

    def _parent_of(self, child_index: int) -> dict:
        child = self.children[child_index]
        parent = self.parents[child["parent_id"]]
        card = self.cards.get(child["chunk_id"], {})
        return {
            "chunk_id": child["chunk_id"],
            "parent_id": parent["parent_id"],
            "sutra_id": child["sutra_id"],
            "sutra_name": child["sutra_name"],
            "work_name": child.get("work_name") or child["sutra_name"],
            "citation": parent["citation"],
            "text": parent["text_simp"],
            "tags": card.get("标签", []),
        }

    def search(self, query: str, mode: str = "infer", alpha: float = 0.35) -> dict:
        t0 = time.perf_counter()
        q_emb = self.encode_queries([query])[0]
        t_emb = time.perf_counter()
        dense = self.child_emb @ q_emb
        bm = np.asarray(self.child_bm25.get_scores(self._tok(query)), dtype=np.float32)
        t_bm = time.perf_counter()

        # 全局 RRF + synth 模式下的按经典分桶保底召回（防止 5200 块的大智度论与 3600 块的涅槃经在初筛层淹没小部经）
        dense_rank = np.argsort(-dense)[:30]
        bm_rank = np.argsort(-bm)[:30]

        rrf: Dict[int, float] = {}
        for rank, idx in enumerate(dense_rank.tolist()):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(bm_rank.tolist()):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        if mode == "synth":
            fast_hybrid = dense + 0.025 * bm
            cand_list = sorted(rrf, key=rrf.get, reverse=True)[:18]
            cand_set = set(cand_list)
            # 从当前累计曝光最低的 8 部经典中各保送内部最相关的 Top-2 切片进入 Reranker 精排池
            under_works = sorted(self.work_indices.keys(), key=lambda w: self.work_exposure.get(w, 0))[:8]
            for w in under_works:
                w_idxs = self.work_indices[w]
                local_top = w_idxs[np.argsort(-fast_hybrid[w_idxs])[:2]]
                for idx in local_top.tolist():
                    if idx not in cand_set:
                        cand_list.append(idx)
                        cand_set.add(idx)
            fused = cand_list[:34]
        else:
            fused = sorted(rrf, key=rrf.get, reverse=True)[:30]

        t_rrf = time.perf_counter()
        rerank_scores = self._rerank(query, fused)
        t_rr = time.perf_counter()

        scored = []
        for idx, score in zip(fused, rerank_scores):
            child = self.children[idx]
            cid = child["chunk_id"]
            wname = child.get("work_name") or child["sutra_name"]
            penalty = 0.0
            if mode == "synth":
                used = self.exposure.get(cid, 0)
                if self.n_answers >= 30 and used / self.n_answers >= 0.03:
                    continue
                chunk_pen = alpha * math.log1p(used)
                work_pen = 0.16 * math.log1p(self.work_exposure.get(wname, 0) / 18.0)
                penalty = chunk_pen + work_pen
            scored.append((idx, score - penalty, score))
        scored.sort(key=lambda x: x[1], reverse=True)

        picked = []
        used_parents = set()
        for idx, final, raw in scored:
            parent_id = self.children[idx]["parent_id"]
            if parent_id in used_parents:
                continue
            item = self._parent_of(idx)
            item["score"] = round(final, 4)
            item["raw_score"] = round(raw, 4)
            item["_idx"] = idx
            picked.append(item)
            used_parents.add(parent_id)
            if len(picked) >= 14:
                break

        positives = []
        for item in picked:
            if not positives:
                positives.append(item)
                continue
            # 两条正例必须来自不同经典（T0374 与 T0375 同属《大般涅槃经》，按 work_name 去重）
            if item["work_name"] != positives[0]["work_name"]:
                positives.append(item)
                break
        if len(positives) < 2 and len(picked) >= 2:
            positives = picked[:2]

        pos_ids = {p["parent_id"] for p in positives}
        pos_tags = set()
        for p in positives:
            pos_tags.update(p.get("tags") or [])
        window = picked[5:14] if len(picked) > 5 else picked[2:]
        best = None
        best_key = (-1, -1.0)
        for item in window:
            if item["parent_id"] in pos_ids:
                continue
            overlap = len(pos_tags.intersection(item.get("tags") or []))
            key = (overlap, item["score"])
            if key > best_key:
                best_key = key
                best = item
        distractor = best or (picked[5] if len(picked) > 5 else None)

        k_dense = self.koan_emb @ q_emb
        k_bm = np.asarray(self.koan_bm25.get_scores(self._tok(query)), dtype=np.float32)
        k_score = k_dense + 0.02 * k_bm
        if mode == "synth":
            k_pen = np.asarray(
                [0.16 * math.log1p(self.koan_exposure.get(k["koan_id"], 0)) for k in self.koans],
                dtype=np.float32,
            )
            k_score = k_score - k_pen
        k_idx = int(np.argmax(k_score))
        koan = self.koans[k_idx]

        if mode == "synth":
            self.n_answers += 1
            for item in positives:
                cid = item["chunk_id"]
                sid = item["sutra_id"]
                wname = item["work_name"]
                self.exposure[cid] = self.exposure.get(cid, 0) + 1
                self.sutra_exposure[sid] = self.sutra_exposure.get(sid, 0) + 1
                self.work_exposure[wname] = self.work_exposure.get(wname, 0) + 1
            kid = koan["koan_id"]
            self.koan_exposure[kid] = self.koan_exposure.get(kid, 0) + 1

        timing = {
            "embed_ms": round((t_emb - t0) * 1000, 2),
            "bm25_ms": round((t_bm - t_emb) * 1000, 2),
            "rrf_ms": round((t_rrf - t_bm) * 1000, 2),
            "rerank_ms": round((t_rr - t_rrf) * 1000, 2),
            "e2e_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return {
            "positives": [{k: v for k, v in p.items() if k != "_idx"} for p in positives],
            "distractor": {k: v for k, v in distractor.items() if k != "_idx"} if distractor else None,
            "koan": {
                "koan_id": koan["koan_id"],
                "master": koan["master"],
                "title": koan["title"],
                "text": koan["text_simp"],
            },
            "timing_ms": timing,
        }

    def save_exposure(self) -> None:
        payload = dict(self.exposure)
        payload["__answers__"] = self.n_answers
        payload["__sutras__"] = self.sutra_exposure
        payload["__works__"] = self.work_exposure
        payload["__koans__"] = self.koan_exposure
        EXPOSURE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_embeddings(device: str = "cuda:0", batch_size: int = 32) -> None:
    """编码全部 15 部经论子切片与公案，并保存 BM25 分词。"""
    import jieba
    import torch
    from transformers import AutoModel, AutoTokenizer

    apply_cpu_thread_limits(16)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    children = load_jsonl(CHILDREN_PATH)
    koans = load_jsonl(KOANS_PATH)
    cards = {c["chunk_id"]: c for c in load_jsonl(CARDS_PATH)} if CARDS_PATH.exists() else {}

    def tokenize(text: str) -> List[str]:
        return [t for t in jieba.lcut(text) if t.strip() and t not in "，。、“”！？；："]

    docs = []
    for child in children:
        card = cards.get(child["chunk_id"], {})
        tags = "、".join(card.get("标签") or [])
        docs.append(f"{card.get('白话','')}\n{tags}\n{child['text_simp']}")
    koan_docs = [k["text_simp"] for k in koans]

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL, padding_side="left", local_files_only=offline)
    model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.bfloat16, local_files_only=offline).to(device)
    model.eval()

    def encode(texts: List[str], query: bool) -> np.ndarray:
        outs = []
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i : i + batch_size]
            if query:
                batch_txt = [f"Instruct: {QUERY_INSTRUCT}\nQuery:{t}" for t in batch_txt]
            batch = tok(batch_txt, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                emb = last_token_pool(hidden, batch["attention_mask"])
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            outs.append(emb.float().cpu().numpy())
            if (i // batch_size) % 25 == 0 or i + batch_size >= len(texts):
                print(f"[embed] {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
        return np.concatenate(outs, axis=0)

    child_emb = encode(docs, query=False)
    koan_emb = encode(koan_docs, query=False)
    np.save(INDEX_DIR / "child_embeddings.npy", child_emb)
    np.save(INDEX_DIR / "koan_embeddings.npy", koan_emb)
    (INDEX_DIR / "child_bm25_tokens.json").write_text(
        json.dumps([tokenize(d) for d in docs], ensure_ascii=False), encoding="utf-8"
    )
    (INDEX_DIR / "koan_bm25_tokens.json").write_text(
        json.dumps([tokenize(d) for d in koan_docs], ensure_ascii=False), encoding="utf-8"
    )
    del model
    torch.cuda.empty_cache()
    print(f"[embed] children {child_emb.shape} koans {koan_emb.shape}", flush=True)
