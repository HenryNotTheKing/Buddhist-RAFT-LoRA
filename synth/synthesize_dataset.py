#!/usr/bin/env python3
"""基于 15 部经论混合检索上下文受控合成 RAFT 数据集（75% 开卷含干扰项 + 25% 闭卷 + Verifier 质检）。"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits, start_resource_monitor
from utils.telemetry import StageTelemetry

from rag.paths import QUESTION_DIR, SYNTH_DIR, TELEMETRY_DIR

CONTEXT_PATH = QUESTION_DIR / "questions_with_context.jsonl"

SYSTEM_PROMPT = (
    "你是一位修行多年的老和尚，熟读《金刚经》、《楞严经》、《楞伽经》、《圆觉经》、《六祖坛经》、"
    "《妙法莲华经》、《无量义经》、《佛说观普贤菩萨行法经》、《大般涅槃经》等大乘经典，"
    "并通达《大智度论》、《大乘起信论》、《摩诃止观》、《修习止观坐禅法要》、《四教义》及禅宗灯录语录。"
    "请契合施主当下的处境，融通经论义理与公案予以开示，字数控制在 400 字以内。"
)

EXAMPLES = [
    (
        "我失业了，没工作了。真惨。",
        "先坐下饮半盏温茶缓一缓。失业之苦，多是把“有工作”的身份认成了自己的全部。"
        "工作来时是行业机会与自身手艺众缘凑成，散了也只是这一段缘尽，你会的手艺、攒的经验哪一样跟着走了？"
        "赵州老和尚讲遇缘则应，这段空窗正好歇口气，想清楚往哪走，该投简历投简历，该补本事补本事，莫自己捆自己。",
    ),
    (
        "公司减薪，房贷还不上，怎么办？",
        "莫先把眼前的减薪当成一辈子的定局。你此刻的内耗，一半是惦记过去的高薪，一半是预支未来断供的恐惧。"
        "先把心定下来，再一件件料理：算清开支砍掉冗余，有余力便找件补缺口的活计，实在周转不开就主动同银行协商缓供。"
        "六祖讲日日是好日，不是日日都顺，是日日都有可着力处，把脚下一步走稳。",
    ),
    (
        "考研分数靠前却没录取，看着全是本校生，咽不下这口气。",
        "咽不下这口气，是因为先立了“外校必受欺”的念头把自己关在怨怼里了。世间成事本是众缘和合，卷面分数只是一缘。"
        "与其盯着别人的名单反复咀嚼，不如回看初心：真想深耕这门学问，落榜便是补短板的增上缘；若另有出路，错过也是替你避开不合的因缘。"
        "今晚先把书桌收拾干净，睡一觉再定去留。",
    ),
    (
        "两个追求者，一个有钱一个长得好看，我该选谁？",
        "钱财与容貌皆是生灭无常的外相，拿它们当安身立命的尺子，迟早要随外境起落受苦。"
        "选人的根本不在对方的条件，而在你自家的本心：同哪个人相处时，心是安稳坦然、不必刻意讨好也不患得患失的？"
        "昔日有人问修行，赵州只道吃茶去。你且撇开旁人的眼光，静坐片刻问问自己同谁吃饭说话最自在，答案便在那里。",
    ),
    (
        "一坐下来想静心，脑子里反而全是乱七八糟的杂念。",
        "平素忙乱时不觉有念，一静下来才看清念头奔涌，这恰如日光底下才见微尘飞舞，并非你今日业障忽然变重。"
        "止观法门最忌拿一个念头去死压另一个念头，越压越躁。先把腰背放松，觉知呼吸出入，杂念来了只管认出它、不跟它跑，念头自会随起随灭。"
        "今晚只坐十五分钟，不求奇效，看清妄念而不随转便是功夫。",
    ),
    (
        "开车出了车祸，对方三个人都在医院抢救，我浑身发抖。",
        "此刻切莫在惊惶自责里空转，第一要务是稳住心神，全力配合医救、垫付医药、承担该负的责任。"
        "祸事已生，懊悔无补于伤者，唯有当下每一分诚心救护、每一桩切实担当，才能在违缘里转重为轻。"
        "先去医院守着把眼前最紧要的手续办妥，少说推诿话，多尽实在力，俯仰无愧便是修行。",
    ),
]

OPENING_HINTS = [
    "直接从对方提到的具体物件、动作或处境切入，开头前六个字禁止出现“施主”二字。",
    "可以温和称呼一声“施主”切入，但切勿说“施主，先……”这类套话，直接回应他的难处。",
    "开门见山点破他心里卡住的那一念，开头前六个字禁止出现“施主”二字。",
    "先接一句平实家常的话稳住他的心神，开头前六个字禁止出现“施主”二字。",
]

RISK_PHRASES = [
    "凡所有相，皆是虚妄",
    "凡所有相",
    "知幻即离",
    "应无所住而生其心",
    "应无所住",
    "本来无一物",
    "何期自性本自具足",
    "何期自性",
    "一切福田，不离方寸",
    "前念著境即烦恼",
    "汝爱我心，我怜汝色",
    "心生则种种法生",
    "诸法所生，唯心所现",
    "饥来吃饭困来眠",
]

# 仅拦截既不在 15 部馆藏经论内、且未在当次检索原文中出现的经名
IN_CORPUS_TITLES = {
    "金刚经", "金刚般若波罗蜜经",
    "楞伽经", "楞伽阿跋多罗宝经",
    "圆觉经", "大方广圆觉修多罗了义经",
    "楞严经", "首楞严经",
    "大乘起信论", "起信论",
    "六祖坛经", "坛经", "法宝坛经",
    "妙法莲华经", "法华经", "法华",
    "无量义经",
    "佛说观普贤菩萨行法经", "观普贤菩萨行法经", "观普贤经",
    "大般涅槃经", "涅槃经", "大涅槃经", "大经",
    "大智度论", "智度论", "释论", "摩诃般若波罗蜜经", "大品经", "大品般若",
    "摩诃止观", "止观", "圆顿止观",
    "修习止观坐禅法要", "小止观", "童蒙止观",
    "四教义",
    "传灯录", "景德传灯录", "五灯会元", "无门关", "碧岩录", "指月录", "信心铭", "证道歌",
}

STRICT_OUT_OF_SCOPE = [
    "地藏经",
    "地藏菩萨本愿经",
    "药师经",
    "药师琉璃光如来本愿功德经",
    "无量寿经",
    "观无量寿佛经",
    "佛说阿弥陀经",
    "金光明经",
    "楞严咒",
    "大悲咒",
]

BANNED_META = [
    "根据参考资料",
    "参考资料",
    "材料一",
    "材料二",
    "材料三",
    "材料四",
    "上述材料",
    "如下材料",
    "材料A",
    "材料B",
    "经文甲",
    "经文乙",
]


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def post_json(api_url: str, model: str, messages: list, max_tokens: int, temperature: float) -> tuple[str, int]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = strip_thinking(data["choices"][0]["message"]["content"])
    usage = data.get("usage") or {}
    tokens = int(usage.get("completion_tokens") or 0)
    return content, tokens


def compact_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def raft_mode(qid: str) -> str:
    return "closed" if int(qid[1:]) % 4 == 0 else "open"


def style_pair(qid: str) -> list[tuple[str, str]]:
    rng = random.Random("style-" + qid)
    return rng.sample(EXAMPLES, 2)


def clip_text(text: str, limit: int = 760) -> str:
    """按句末标点完整截断，避免断在半句古文中间。"""
    text = re.sub(r"\s+", "", text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for idx in range(len(cut) - 1, max(int(limit * 0.65), 0), -1):
        if cut[idx] in "。！？）」』":
            return cut[: idx + 1]
    return cut


def clean_display_sutra_name(name: str) -> str:
    return name.replace("(南本)", "")


def teacher_messages(row: dict, mode: str, correction: str = "") -> list[dict]:
    qid = row["qid"]
    examples = style_pair(qid)
    hint = OPENING_HINTS[int(qid[1:]) % len(OPENING_HINTS)]
    example_block = "\n\n".join(f"问：{q}\n答：{a}" for q, a in examples)

    blocks = []
    for label, item in (("甲", row["positives"][0]), ("乙", row["positives"][1])):
        blocks.append(f"【经论{label}】{clip_text(item['text'])}")
    blocks.append(f"【公案】{clip_text(row['koan']['text'], 380)}")

    sutra_a = clean_display_sutra_name(row["positives"][0]["sutra_name"])
    sutra_b = clean_display_sutra_name(row["positives"][1]["sutra_name"])

    if mode == "open":
        cite_rule = (
            f"请自然点明《{sutra_a}》或《{sutra_b}》的经论名（至少点出一部），"
            "并从下面原文中挑 1 到 2 句最契机的短句，一字不差地放进「」里化用（每处引文不超过 35 字），再融进公案机锋。"
        )
    else:
        cite_rule = (
            f"这条用于闭卷内化训练：请吸收下面《{sutra_a}》、《{sutra_b}》与公案的义理，可以点出经论名或禅师公案，"
            "但尽量用现代白话把法义讲透，若用「」引原文只引简短关键句（且必须是下面原文里连续出现的字），切勿抄长段生僻古文。"
        )

    fix = f"\n上一稿未通过质检，原因：{correction}。请严格修正并重写，只输出正文。\n" if correction else ""
    user = (
        "下面两则只参考温厚平实的白话语气：先接住眼前具体的难处，再以佛法止观或经论义理点破执念，最后落到今天就能做的一件实在小事。"
        "不要照搬范例里的句子。\n\n"
        f"{example_block}\n\n"
        f"提问者的话：\n{row['question']}\n\n"
        f"{cite_rule}\n"
        "凡是用「」标出的引文，必须是下面给定原文里逐字连续存在的子串，绝不可凭记忆改字或另编句子。\n\n"
        + "\n\n".join(blocks)
        + f"\n\n开场要求：{hint}\n"
        "硬性要求：总字数 260 到 365 字；禁绝“善哉”“阿弥陀佛”开场；"
        "禁绝“根据参考资料”“材料一”“经论甲”等字眼；不要分点列举；只输出开示正文。"
        + fix
    )
    return [
        {"role": "system", "content": "你是一位通达大乘经论与禅观的老和尚，按要求直接输出开示正文。"},
        {"role": "user", "content": user},
    ]


def allowed_source(row: dict) -> str:
    parts = [clip_text(item["text"]) for item in row["positives"][:2]]
    parts.append(clip_text(row["koan"]["text"], 380))
    return "".join(parts)


def extract_quotes(text: str) -> list[str]:
    found = re.findall(r"「([^」]{4,80})」", text)
    found += re.findall(r"『([^』]{4,80})』", text)
    return found


def verify(answer: str, row: dict, mode: str) -> list[str]:
    reasons = []
    n = compact_len(answer)
    if n < 180:
        reasons.append("too_short")
    elif n > 395:
        reasons.append("too_long")
    head = answer.lstrip()[:16]
    if head.startswith("善哉") or "阿弥陀佛" in head:
        reasons.append("stock_opening")
    # 防止 97% 样本千篇一律以“施主”二字开头：75% 桶禁止以“施主”起头
    if int(row["qid"][1:]) % 4 != 1 and answer.lstrip()[:6].startswith("施主"):
        reasons.append("shizhu_opening_monopoly")
    if "【出处" in answer or "【公案" in answer or "·正文" in answer:
        reasons.append("internal_tag_leak")
    for phrase in BANNED_META:
        if phrase in answer:
            reasons.append("meta_reference")
            break
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    listy = sum(
        1 for ln in lines if re.match(r"^(?:\d+[\.、．]|[一二三四五六七八九十][、.．]|[-*•])", ln)
    )
    if listy >= 2:
        reasons.append("list_format")

    source = allowed_source(row)
    for quote in extract_quotes(answer):
        qc = re.sub(r"\s+", "", quote)
        if qc not in source:
            reasons.append("quote_not_in_context")
            break
    # 校验《经名》云“……”双引号古文引句同样不得脱离上下文编造
    for m in re.finditer(r"《[^》]+》[^“「\n]{0,8}[云言说道讲称有言][:：]?\s*“([^”]{6,60})”", answer):
        qc = re.sub(r"\s+", "", m.group(1))
        if qc not in source:
            reasons.append("quote_not_in_context")
            break
    for phrase in RISK_PHRASES:
        if phrase in answer and phrase not in source:
            reasons.append("high_risk_not_in_context")
            break
    for name in STRICT_OUT_OF_SCOPE:
        if name in answer and name not in source:
            reasons.append("out_of_scope_sutra")
            break
    if mode == "open" and "《" not in answer:
        reasons.append("missing_sutra_title")
    return reasons


def training_user(row: dict, mode: str) -> str:
    if mode == "closed":
        return f"施主问：{row['question']}"
    rng = random.Random("raft-" + row["qid"])
    materials = [clip_text(item["text"]) for item in row["positives"][:2]]
    if row.get("distractor"):
        materials.append(clip_text(row["distractor"]["text"]))
    materials.append(clip_text(row["koan"]["text"], 380))
    rng.shuffle(materials)
    body = "\n\n".join(f"【材料】\n{m}" for m in materials)
    return (
        "下面有几则材料，次序与是否相关都不必在意。"
        "请直接回答施主，不要点名材料编号，也不要说“根据参考资料”。\n\n"
        f"{body}\n\n施主问：{row['question']}"
    )


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sync_existing_system_prompt(path: Path) -> int:
    """将已生成样本中的 system prompt 统一升级为涵盖全部 15 部经论的新版 SYSTEM_PROMPT，保留原问答内容不变。"""
    if not path.exists():
        return 0
    rows = load_jsonl(path)
    updated = 0
    tmp = path.with_suffix(".sync.jsonl")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            if r.get("messages") and r["messages"][0]["role"] == "system":
                if r["messages"][0]["content"] != SYSTEM_PROMPT:
                    r["messages"][0]["content"] = SYSTEM_PROMPT
                    updated += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return updated


def eligible(row: dict) -> bool:
    pos = row.get("positives") or []
    if len(pos) < 2:
        return False
    w0 = pos[0].get("work_name") or pos[0]["sutra_name"].replace("(南本)", "")
    w1 = pos[1].get("work_name") or pos[1]["sutra_name"].replace("(南本)", "")
    if w0 == w1:
        return False
    if not row.get("koan"):
        return False
    return True


def os_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    return [x.strip() for x in raw.split(",") if x.strip().isdigit()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, default=SYNTH_DIR / "raft_3000.jsonl")
    parser.add_argument("--stats", type=Path, default=SYNTH_DIR / "synthesis_verifier_stats.json")
    args = parser.parse_args()

    apply_cpu_thread_limits(16)
    gpu_ids = [int(x) for x in os_gpu_ids()]
    monitor = start_resource_monitor(str(SYNTH_DIR), "buddhist_synth_15sutras", monitor_gpu_ids=gpu_ids or None)
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)

    synced = sync_existing_system_prompt(args.out)
    if synced:
        print(f"[synth] synced system prompt on {synced} preserved records", flush=True)

    wanted = {s.strip() for s in args.splits.split(",") if s.strip()}
    rows = [r for r in load_jsonl(CONTEXT_PATH) if r["split"] in wanted and eligible(r)]
    rows = rows[: args.limit]
    done_rows = load_jsonl(args.out)
    done = {r["qid"] for r in done_rows}
    pending = [r for r in rows if r["qid"] not in done]
    print(f"[synth] preserved={len(done)} pending={len(pending)} total_target={len(rows)}", flush=True)

    lock = threading.Lock()
    reasons = Counter()
    attempts = Counter()
    written = len(done)
    tokens = 0
    failed = []

    def work(row: dict) -> dict:
        mode = raft_mode(row["qid"])
        correction = ""
        last = ""
        last_reasons: list[str] = []
        used_tokens = 0
        for attempt in range(1, 4):
            messages = teacher_messages(row, mode, correction)
            temperature = 0.55 + 0.15 * (attempt - 1)
            answer, ntok = post_json(args.api_url, args.model, messages, 700, temperature)
            used_tokens += ntok
            last = answer
            last_reasons = verify(answer, row, mode)
            if not last_reasons:
                return {
                    "ok": True,
                    "answer": answer,
                    "attempts": attempt,
                    "tokens": used_tokens,
                    "reasons": [],
                }
            correction = "、".join(last_reasons)
            with lock:
                for reason in last_reasons:
                    reasons[reason] += 1
        return {
            "ok": False,
            "answer": last,
            "attempts": 3,
            "tokens": used_tokens,
            "reasons": last_reasons,
        }

    stage = StageTelemetry("stage3_raft_synth", "15部经论RAFT受控合成", TELEMETRY_DIR, gpu_ids or None)
    try:
        with stage, args.out.open("a", encoding="utf-8") as fout, (args.out.with_suffix(".rejects.jsonl")).open("a", encoding="utf-8") as frej:
            with ThreadPoolExecutor(max_workers=min(args.concurrency, 16)) as pool:
                futures = {pool.submit(work, row): row for row in pending}
                for fut in as_completed(futures):
                    row = futures[fut]
                    result = fut.result()
                    mode = raft_mode(row["qid"])
                    with lock:
                        attempts[str(result["attempts"])] += 1
                        tokens += result["tokens"]
                        if result["ok"] and result["attempts"] == 1:
                            reasons["first_pass"] += 1
                    record = {
                        "qid": row["qid"],
                        "split": row["split"],
                        "theme": row["theme"],
                        "scene": row["scene"],
                        "raft": mode,
                        "question": row["question"],
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": training_user(row, mode)},
                            {"role": "assistant", "content": result["answer"]},
                        ],
                        "positives": [
                            {
                                "chunk_id": p["chunk_id"],
                                "sutra_id": p["sutra_id"],
                                "sutra_name": p["sutra_name"],
                            }
                            for p in row["positives"][:2]
                        ],
                        "koan_id": row["koan"]["koan_id"],
                        "distractor_id": (row.get("distractor") or {}).get("chunk_id"),
                        "attempts": result["attempts"],
                        "answer_chars": compact_len(result["answer"]),
                    }
                    with lock:
                        if result["ok"]:
                            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                            fout.flush()
                            written += 1
                            if written % 25 == 0 or written == len(rows):
                                print(
                                    f"[synth] ok {written}/{len(rows)} {row['qid']} ({row['split']}) attempts={result['attempts']} chars={record['answer_chars']}",
                                    flush=True,
                                )
                        else:
                            record["reject_reasons"] = result["reasons"]
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                            frej.flush()
                            failed.append(row["qid"])
                            print(f"[synth] reject {row['qid']} {result['reasons']}", flush=True)

            final_rows = load_jsonl(args.out)
            sutra_mentions = Counter()
            chunk_hist = Counter()
            raft_counts = Counter()
            split_counts = Counter()
            for item in final_rows:
                raft_counts[item["raft"]] += 1
                split_counts[item["split"]] += 1
                for pos in item["positives"]:
                    sutra_mentions[pos["sutra_name"]] += 1
                    chunk_hist[pos["chunk_id"]] += 1

            stats = {
                "requested_this_run": len(pending),
                "preserved_from_before": len(done),
                "written_total": len(final_rows),
                "splits": dict(split_counts),
                "raft": dict(raft_counts),
                "rejected": failed,
                "attempt_histogram": dict(attempts),
                "reason_counts": dict(reasons),
                "first_pass": reasons.get("first_pass", 0),
                "first_pass_rate": round(reasons.get("first_pass", 0) / len(pending), 4) if pending else 1.0,
                "completion_tokens": tokens,
                "sutra_mentions": dict(sutra_mentions),
                "unique_chunks_cited": len(chunk_hist),
                "top20_chunks": chunk_hist.most_common(20),
            }
            args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
            TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
            (TELEMETRY_DIR / "synthesis_verifier_stats.json").write_text(
                json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps({k: v for k, v in stats.items() if k != "top20_chunks"}, ensure_ascii=False, indent=2), flush=True)
            stage.update(items=len(final_rows) - len(done), tokens=tokens, first_pass_rate=stats["first_pass_rate"], total_items=len(final_rows))
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
