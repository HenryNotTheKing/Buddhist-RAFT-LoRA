#!/usr/bin/env python3
"""清洗 CBETA 全部 15 部经论（去序跋碑铭咒语、繁转简、异体字归一），构建父子双层切片与 105 则公案池。"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits, start_resource_monitor
from rag.paths import CORPUS_DIR, DATA_DIR
from rag.koan_pool import KOANS

OUT_DIR = CORPUS_DIR

CHILD_LO, CHILD_HI, CHILD_OVERLAP = 200, 280, 40
PARENT_LO, PARENT_HI = 600, 800

# 正文中不得残留的序跋碑铭与校勘标记
LEAK_MARKERS = [
    "苏轼书",
    "苏子瞻",
    "蒋之奇",
    "德异撰",
    "契嵩撰",
    "许洞撰",
    "智恺作",
    "柳宗元撰",
    "刘禹锡撰",
    "缘起外纪",
    "赐谥大鉴",
    "佛衣铭",
    "朝议大夫直龙图阁",
    "永乐十八年四月十七日",
    "妙法莲华经后序",
    "萧齐荆州隐士刘虬作",
    "后秦释道朗撰",
    "高野山出涅槃经梵文断片",
    "长安释僧叡述",
    "翰林学士守右补阙安定梁肃述",
]

VARIANT_MAP = {
    "覩": "睹",
    "鉢": "钵",
    "呪": "咒",
    "旛": "幡",
    "罏": "炉",
    "𦕈": "眇",
    "㲲": "叠",
    "䠒": "跪",
    "灋": "法",
    "麁": "粗",
}

PROPER_FIXES = [
    ("只树", "祇树"),
    ("只园", "祇园"),
    ("只桓", "祇桓"),
    ("只陀", "祇陀"),
    ("干闼婆", "乾闼婆"),
    ("干达婆", "乾闼婆"),
    ("阿耨多罗三藐三菩提", "阿耨多罗三藐三菩提"),
]

SUTRAS = [
    {
        "id": "T0235",
        "name": "金刚经",
        "work": "金刚经",
        "sect": "zen",
        "files": ["T0235_001.txt"],
        "start": r"如是我[聞闻]",
        "end": r"(?m)^真言\s*$",
    },
    {
        "id": "T0670",
        "name": "楞伽经",
        "work": "楞伽经",
        "sect": "zen",
        "files": [f"T0670_{i:03d}.txt" for i in range(1, 5)],
        "start": r"一切佛语心品",
        "end": None,
    },
    {
        "id": "T0842",
        "name": "圆觉经",
        "work": "圆觉经",
        "sect": "zen",
        "files": ["T0842_001.txt"],
        "start": r"如是我[聞闻]",
        "end": None,
    },
    {
        "id": "T0945",
        "name": "楞严经",
        "work": "楞严经",
        "sect": "zen",
        "files": [f"T0945_{i:03d}.txt" for i in range(1, 11)],
        "start": r"如是我[聞闻]",
        "end": None,
    },
    {
        "id": "T1666",
        "name": "大乘起信论",
        "work": "大乘起信论",
        "sect": "zen",
        "files": ["T1666_001.txt"],
        "start": r"归命尽十方|歸命盡十方",
        "end": None,
    },
    {
        "id": "T2008",
        "name": "六祖坛经",
        "work": "六祖坛经",
        "sect": "zen",
        "files": ["T2008_001.txt"],
        "start": r"(?m)^行由第一\s*$",
        "end": r"六祖大师法宝坛经\(终\)|六祖大師法寶壇經\(終\)",
    },
    # 新增 9 部经论（data/ 目录全量覆盖）
    {
        "id": "T0262",
        "name": "妙法莲华经",
        "work": "妙法莲华经",
        "sect": "tiantai",
        "files": [f"T0262_{i:03d}.txt" for i in range(1, 8)],
        "start": r"序品第一\s*\n\s*如是我闻",
        "end": r"妙法莲华经后序",
    },
    {
        "id": "T0276",
        "name": "无量义经",
        "work": "无量义经",
        "sect": "tiantai",
        "files": ["T0276_001.txt"],
        "start": r"德行品第一",
        "end": None,
    },
    {
        "id": "T0277",
        "name": "佛说观普贤菩萨行法经",
        "work": "佛说观普贤菩萨行法经",
        "sect": "tiantai",
        "files": ["T0277_001.txt"],
        "start": r"如是我闻",
        "end": None,
    },
    {
        "id": "T0374",
        "name": "大般涅槃经",
        "work": "大般涅槃经",
        "sect": "nirvana",
        "files": [f"T0374_{i:03d}.txt" for i in range(1, 41)],
        "start": r"寿命品第一\s*\n\s*如是我闻",
        "end": r"高野山出涅槃经梵文断片",
    },
    {
        "id": "T0375",
        "name": "大般涅槃经(南本)",
        "work": "大般涅槃经",
        "sect": "nirvana",
        "files": [f"T0375_{i:03d}.txt" for i in range(1, 37)],
        "start": r"序品第一\s*\n\s*如是我闻",
        "end": None,
    },
    {
        "id": "T1509",
        "name": "大智度论",
        "work": "大智度论",
        "sect": "madhyamaka",
        "files": [f"T1509_{i:03d}.txt" for i in range(1, 101)],
        "start": r"智度大道佛从来",
        "end": r"究摩罗耆婆法师，以秦弘始三年",
    },
    {
        "id": "T1911",
        "name": "摩诃止观",
        "work": "摩诃止观",
        "sect": "tiantai",
        "files": [f"T1911_{i:03d}.txt" for i in range(1, 11)],
        "start": r"止观明静，前代未闻",
        "end": None,
    },
    {
        "id": "T1915",
        "name": "修习止观坐禅法要",
        "work": "修习止观坐禅法要",
        "sect": "tiantai",
        "files": ["T1915_001.txt"],
        "start": r"诸恶莫作，众善奉行",
        "end": r"修习止观坐禅法要\(终\)",
    },
    {
        "id": "T1929",
        "name": "四教义",
        "work": "四教义",
        "sect": "tiantai",
        "files": [f"T1929_{i:03d}.txt" for i in range(1, 13)],
        "start": r"夫众生机缘不一",
        "end": None,
    },
]

CHAPTER_RES = [
    re.compile(r"^(行由|般若|疑问|定慧|坐禅|忏悔|机缘|顿渐|宣诏|付嘱)第[一二三四五六七八九十百]+"),
    re.compile(r"^(具缘|诃欲|弃盖|调和|方便行?|正修行?|善根?发|觉知?魔事?|治病|证果)第[一二三四五六七八九十]+"),
    re.compile(r"一切佛语心品(?:第[一二三四五六七八九十]+)?(?:之[一二三四])?"),
    re.compile(r"^(?:初说|次说)?(因缘分|立义分|解释分|修行信心分|劝修利益分)"),
    re.compile(r"于是([\u4e00-\u9fff]{2,8})菩萨在大众中"),
    re.compile(r"^(文殊师利菩萨章|普贤菩萨章)"),
    re.compile(r"^[\u4e00-\u9fff]{2,18}品第[一二三四五六七八九十百]+(?:之[一二三四五六七八九十]+)?"),
    re.compile(r"[\u4e00-\u9fff]{2,16}释论第[一二三四五六七八九十百]+"),
    re.compile(r"^○?第[一二三四五六七八九十]+[、，]?(?:略|正|广|约)?[\u4e00-\u9fff]{2,14}"),
]

VOL_RE = re.compile(r"卷(第?[一二三四五六七八九十百零〇两]+(?:[\(（][上下中][\)）])?)")
MANTRA_PAREN_RE = re.compile(r"[（\(][^）\)]{0,8}[）\)]")
BYLINE_RE = re.compile(
    r"^(?:后秦|姚秦|北凉|萧齐|刘宋|宋代|宋元嘉年|隋|唐|天竺|龙树菩萨|天台|门人灌顶).{0,24}(?:译|奉\s*诏译|造|说|述|记|撰|加之)$"
)


def strip_cbeta_header(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if s.startswith("#"):
            continue
        if s.startswith("No. ") or s.startswith("No．") or re.match(r"^No\.\s*\d+", s):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines)


def apply_variants(text: str) -> str:
    for src, dst in VARIANT_MAP.items():
        text = text.replace(src, dst)
    return text


def to_simplified(converter, text: str) -> str:
    text = apply_variants(text)
    simp = converter.convert(text)
    for src, dst in PROPER_FIXES:
        simp = simp.replace(src, dst)
    return simp


def is_mantra(text: str) -> bool:
    if len(MANTRA_PAREN_RE.findall(text)) >= 8:
        return True
    if (text.count("（") + text.count("(")) >= 12 and (text.count("）") + text.count(")")) >= 12:
        return True
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    if len(text) > 80 and cjk / max(len(text), 1) < 0.45:
        return True
    return False


def is_banner_line(line: str) -> bool:
    s = re.sub(r"\s+", "", line.strip())
    if not s:
        return False
    if BYLINE_RE.match(s):
        return True
    if len(s) <= 40 and ("经卷" in s or "论卷" in s or s.endswith("卷第一") or "一卷" == s[-2:]):
        return True
    if re.fullmatch(r".{0,30}卷[第]?[一二三四五六七八九十百]+(?:[\(（][上下中][\)）])?", s) and len(s) <= 48:
        return True
    if s in {"目录终", "目录", "附", "真言", "无量义经", "佛说观普贤菩萨行法经"}:
        return True
    return False


def cut_body(simp: str, spec: dict) -> str:
    m = re.search(spec["start"], simp)
    if not m:
        raise RuntimeError(f"{spec['id']} 找不到正文起点: {spec['start']}")
    body = simp[m.start() :]
    if spec["end"]:
        em = re.search(spec["end"], body)
        if em:
            body = body[: em.start()]
    return body.strip()


def split_sentences(text: str) -> List[str]:
    text = text.replace("\u3000", "")
    text = re.sub(r"[ \t]+", "", text)
    text = re.sub(r"\n+", "\n", text)
    parts = re.split(r"(?<=[。！？])", text.replace("\n", ""))
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= CHILD_HI:
            out.append(p)
            continue
        sub = re.split(r"(?<=[，；])", p)
        buf = ""
        for s in sub:
            if len(buf) + len(s) <= CHILD_HI:
                buf += s
            else:
                if buf:
                    out.append(buf)
                while len(s) > CHILD_HI:
                    out.append(s[:CHILD_HI])
                    s = s[CHILD_HI - CHILD_OVERLAP :]
                buf = s
        if buf:
            out.append(buf)
    return out


def pack_children(sentences: List[str]) -> List[str]:
    chunks: List[str] = []
    buf = ""

    def close(text: str) -> None:
        text = text.strip()
        if text:
            chunks.append(text)

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if not buf:
            buf = sent
            continue
        if len(buf) + len(sent) <= CHILD_HI:
            buf += sent
            continue
        if len(buf) >= CHILD_LO:
            close(buf)
            buf = buf[-CHILD_OVERLAP:] + sent
            if len(buf) > CHILD_HI:
                buf = sent
            continue
        buf += sent
        if len(buf) > CHILD_HI:
            close(buf[:CHILD_HI])
            buf = buf[CHILD_HI - CHILD_OVERLAP :]
    if buf:
        if chunks and len(buf) < CHILD_LO:
            tail = buf[CHILD_OVERLAP:] if buf.startswith(chunks[-1][-CHILD_OVERLAP:]) else buf
            merged = chunks[-1] + tail
            if len(merged) <= CHILD_HI + 30:
                chunks[-1] = merged
            else:
                close(buf)
        else:
            close(buf)
    return [c for c in chunks if len(c) >= 60]


def core_text(chunk: str, prev: Optional[str]) -> str:
    if prev and chunk.startswith(prev[-CHILD_OVERLAP:]):
        return chunk[CHILD_OVERLAP:]
    return chunk


def detect_chapter(text: str, current: str, sutra_name: str) -> str:
    s = text.strip()
    if len(s) <= 45 and s.startswith(sutra_name) and "品第" in s:
        s = s[len(sutra_name) :].strip()
    head = s[:45]
    for cre in CHAPTER_RES:
        m = cre.search(head) or cre.search(s[:80])
        if m:
            return m.group(0).lstrip("○")[:36]
    return current


def load_sutra_simp(spec: dict, converter) -> str:
    blobs = []
    for name in spec["files"]:
        path = DATA_DIR / spec["id"] / name
        if not path.exists():
            raise FileNotFoundError(path)
        raw = path.read_text(encoding="utf-8")
        blobs.append(strip_cbeta_header(raw))
    trad = "\n".join(blobs)
    simp = to_simplified(converter, trad)
    return cut_body(simp, spec)


def chunk_sutra(spec: dict, text: str) -> Tuple[List[dict], List[dict]]:
    lines = text.splitlines()
    blocks: List[Tuple[str, str, str]] = []
    vol = "卷一"
    chapter = "正文"
    buf: List[str] = []

    def flush():
        nonlocal buf
        para = "".join(x.strip() for x in buf).strip()
        buf = []
        if not para or is_mantra(para) or is_banner_line(para):
            return
        blocks.append((vol, chapter, para))

    for line in lines:
        s = line.strip()
        if not s:
            flush()
            continue
        # 先识别同行的品名（例如 大智度初序品中缘起义释论第一(卷第一)）
        chapter = detect_chapter(s, chapter, spec["name"])
        vm = VOL_RE.search(s)
        if vm and len(s) <= 55:
            flush()
            vol = "卷" + vm.group(1).replace("第", "")
            continue
        if is_banner_line(s):
            flush()
            continue
        if len(s) <= 36 and detect_chapter(s, "", spec["name"]):
            flush()
            continue
        buf.append(s)
    flush()

    grouped_sents: Dict[Tuple[str, str], List[str]] = {}
    order: List[Tuple[str, str]] = []
    for v, ch, para in blocks:
        key = (v, ch)
        if key not in grouped_sents:
            grouped_sents[key] = []
            order.append(key)
        grouped_sents[key].extend(split_sentences(para))

    children_raw: List[Tuple[str, str, str]] = []
    for key in order:
        v, ch = key
        for sent_group in pack_children(grouped_sents[key]):
            children_raw.append((v, ch, sent_group))

    children: List[dict] = []
    parents: List[dict] = []
    groups: Dict[Tuple[str, str], List[str]] = {}
    order = []
    for v, ch, ctext in children_raw:
        key = (v, ch)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(ctext)

    child_idx = 0
    parent_idx = 0
    for v, ch in order:
        texts = groups[(v, ch)]
        cores = []
        prev = None
        for t in texts:
            cores.append(core_text(t, prev))
            prev = t
        buckets: List[List[int]] = []
        cur: List[int] = []
        n = 0
        for i, core in enumerate(cores):
            if cur and n + len(core) > PARENT_HI and n >= int(PARENT_LO * 0.72):
                buckets.append(cur)
                cur = [i]
                n = len(core)
            else:
                cur.append(i)
                n += len(core)
        if cur:
            buckets.append(cur)
        for bucket in buckets:
            parent_idx += 1
            pid = f"{spec['id']}-p{parent_idx:04d}"
            cite = f"【出处：《{spec['name']}》·{v}·{ch}】"
            parent_body = "".join(cores[i] for i in bucket).strip()
            child_ids = []
            for i in bucket:
                child_idx += 1
                cid = f"{spec['id']}-c{child_idx:04d}"
                child_ids.append(cid)
                children.append(
                    {
                        "chunk_id": cid,
                        "parent_id": pid,
                        "sutra_id": spec["id"],
                        "sutra_name": spec["name"],
                        "work_name": spec["work"],
                        "sect": spec["sect"],
                        "volume": v,
                        "chapter": ch,
                        "text_simp": texts[i],
                        "char_len": len(texts[i]),
                        "citation": cite,
                    }
                )
            parents.append(
                {
                    "parent_id": pid,
                    "sutra_id": spec["id"],
                    "sutra_name": spec["name"],
                    "work_name": spec["work"],
                    "sect": spec["sect"],
                    "volume": v,
                    "chapter": ch,
                    "child_ids": child_ids,
                    "citation": cite,
                    "text_simp": cite + parent_body,
                    "char_len": len(parent_body),
                }
            )
    return children, parents


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    apply_cpu_thread_limits(16)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from utils.telemetry import StageTelemetry

    monitor = start_resource_monitor(str(OUT_DIR), "buddhist_build_corpus_15")
    try:
        from opencc import OpenCC

        converter = OpenCC("t2s")
        all_children: List[dict] = []
        all_parents: List[dict] = []
        per_sutra = []
        with StageTelemetry("stage1_clean_chunk", "15部经论语料清洗与父子切片") as tel:
            for spec in SUTRAS:
                body = load_sutra_simp(spec, converter)
                for marker in LEAK_MARKERS:
                    if marker in body:
                        raise RuntimeError(f"{spec['id']} 正文仍含序跋标记: {marker}")
                children, parents = chunk_sutra(spec, body)
                all_children.extend(children)
                all_parents.extend(parents)
                per_sutra.append(
                    {
                        "sutra_id": spec["id"],
                        "sutra_name": spec["name"],
                        "work_name": spec["work"],
                        "sect": spec["sect"],
                        "body_chars": len(body),
                        "n_children": len(children),
                        "n_parents": len(parents),
                        "preview": body[:100].replace("\n", ""),
                    }
                )
                print(
                    f"[corpus] {spec['id']} {spec['name']} 正文 {len(body):,} 字, child {len(children)}, parent {len(parents)}",
                    flush=True,
                )

            if len(KOANS) < 100:
                raise RuntimeError(f"公案池不足 100 则: {len(KOANS)}")

            koan_rows = []
            for k in KOANS:
                koan_rows.append(
                    {
                        "koan_id": k["id"],
                        "master": k["master"],
                        "title": k["title"],
                        "themes": k["themes"],
                        "sect": "zen",
                        "source": "灯录公案",
                        "text_simp": f"【公案·{k['master']}·{k['title']}】" + str(k["text"]),
                        "char_len": len(str(k["text"])),
                    }
                )

            write_jsonl(OUT_DIR / "children.jsonl", all_children)
            write_jsonl(OUT_DIR / "parents.jsonl", all_parents)
            write_jsonl(OUT_DIR / "koans.jsonl", koan_rows)

            child_lens = [c["char_len"] for c in all_children] or [0]
            parent_lens = [p["char_len"] for p in all_parents] or [0]
            stats = {
                "n_sutras": len(per_sutra),
                "n_children": len(all_children),
                "n_parents": len(all_parents),
                "n_koans": len(koan_rows),
                "child_len_min": min(child_lens),
                "child_len_max": max(child_lens),
                "child_len_mean": round(sum(child_lens) / len(child_lens), 1),
                "parent_len_min": min(parent_lens),
                "parent_len_max": max(parent_lens),
                "parent_len_mean": round(sum(parent_lens) / len(parent_lens), 1),
                "body_chars_total": sum(x["body_chars"] for x in per_sutra),
                "per_sutra": per_sutra,
            }
            (OUT_DIR / "corpus_stats.json").write_text(
                json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps({k: stats[k] for k in stats if k != "per_sutra"}, ensure_ascii=False), flush=True)
            tel.update(
                items=len(all_children),
                tokens=stats["body_chars_total"],
                n_parents=len(all_parents),
                n_koans=len(koan_rows),
                n_sutras=len(per_sutra),
            )
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
