#!/usr/bin/env python3
"""为子切片生成白话义理卡，并按 12 个主题分场景生成提问池。

提问不混入已有的 100 条审计题。每一类先固定具体生活场景，再要求模型写出
细节互不重复的第一人称提问，后续用向量相似度做分层去重。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.runtime import apply_cpu_thread_limits

from rag.paths import CARDS_PATH, CHILDREN_PATH, QUESTION_DIR, QUESTIONS_RAW

# 12 类 × 10 个具体场景。场景只约束处境，具体提问由模型展开。
THEMES: List[Dict[str, object]] = [
    {
        "name": "人生意义与存在焦虑",
        "scenes": [
            "名校毕业在省会做行政，每天复制粘贴材料，觉得书白读了",
            "三十八岁、有两个孩子，凌晨还在送外卖，不知道这样过完一生算什么",
            "中学教师刚退休，白天对着电视发呆，不知道自己还要做什么",
            "创业公司被收购，期权归零，人还坐在原来的工位上",
            "县城体制内上班，同学都在一线城市，觉得自己的日子被定死了",
            "全职照顾卧床配偶第七年，问自己除了照料还算不算活着",
            "做自媒体三年，账号停更后没人联系，不知道自己除了数据还是谁",
            "学美术的人转行卖保险，觉得原来的理想已经死了",
            "留学回来专业对不上工作，住在父母家，被说成废了",
            "每天健身、打卡、很勤奋，心里却觉得做什么都没有意义",
        ],
    },
    {
        "name": "婚恋与亲密关系",
        "scenes": [
            "相亲对象家境很好，说话却常常轻蔑",
            "同居三年，对方一直不肯去领证",
            "发现配偶和同事一起旅行的照片",
            "离婚后自己带孩子，前任突然说想复合",
            "异地恋谈了很久，对方总说再等等、再忙一阵",
            "自己条件普通，喜欢的人下个月要订婚",
            "刚领结婚证，发现对方有一笔没有说过的网贷",
            "长期被冷淡对待，一问就说是你想太多",
            "同时有两个追求者，一个过日子稳，一个相处很开心",
            "丧偶不到一年，亲戚介绍新对象，自己觉得对不起离去的人",
        ],
    },
    {
        "name": "职场金钱与生存",
        "scenes": [
            "房贷还剩两个月存款，工资已经被降了",
            "公司优化名单里有自己，赔偿方案谈不拢",
            "项目出错，领导让自己写检讨，方案其实是别人定的",
            "想赚外快去做网络刷单，钱付出去后对方消失",
            "合伙开店，另一个人把账上的钱转走了",
            "在乡镇当公务员，想辞职，父母说千万别傻",
            "月薪不高，信用卡越刷越多，开始用一张还另一张",
            "工地结了四个月工资，包工头总说下个月",
            "被裁后不敢告诉家里，白天仍假装去上班",
            "把应急的钱拿去加杠杆炒股，账户已经穿仓",
        ],
    },
    {
        "name": "家庭父母与子女",
        "scenes": [
            "父母一打电话就拿亲戚家的孩子作比较",
            "读初中的孩子锁门打游戏，不去学校",
            "父母拆迁分房，兄弟姐妹为了两套房翻脸",
            "母亲用哭闹和寻死威胁，干涉衣服、朋友和回家时间",
            "父亲中风三年，兄妹把照料全推给自己",
            "一个人带孩子，加班时只能把孩子留在家里",
            "婆婆带孙总是追着喂饭、偷着给糖，一说就摔脸",
            "家里重男轻女，工作后还被要求贴补弟弟买房",
            "周围家长给幼儿园孩子报很多班，自己不想逼又害怕落后",
            "过年被催生，也被要求给家族活动出钱",
        ],
    },
    {
        "name": "学业考试与竞争",
        "scenes": [
            "考研差几分，不知道再考一年还是去一所普通学校",
            "毕业后全职考公务员，已经几次差一点点",
            "读博多年论文发不出，导师当众说自己笨",
            "大学高年级才发现完全不喜欢现在的专业",
            "平时模拟很好，一到正式考试就失眠、脑子空白",
            "专科学历找工作被卡，聚会不敢提学校",
            "买了很多课，学两天就放弃，觉得自己散漫",
            "做设计或文字，发现新工具又快又便宜，手艺像没用了",
            "保研名额给了别人，自己成绩并不差",
            "艺考落榜，家里为了集训已经花了不少钱",
        ],
    },
    {
        "name": "生老病死与灾祸",
        "scenes": [
            "体检发现肿瘤，下周住院，人还年轻",
            "一起吃饭的朋友第二天突发心梗去世",
            "慢性病疼了好多年，止痛和副作用两边耗着",
            "过了三十，很在意皱纹白发，想去做医美",
            "工伤后留下残疾，觉得街上的人都在看自己",
            "抑郁反复，一停药就垮，不知道还能靠什么",
            "失眠几个月，越想睡越醒，凌晨盯着天花板",
            "养了十几年的猫或狗去世，家里突然空了",
            "开车发生事故，对方车上的人还在医院",
            "没什么症状也反复体检，很怕自己突然会死",
        ],
    },
    {
        "name": "人际冲突与恩怨",
        "scenes": [
            "最信任的朋友借了一笔钱后失联",
            "熟人在背后散布自己作风不好，解释也没人信",
            "人多就不敢说话，别人皱眉就觉得是自己的错",
            "楼上深夜拖椅子、跑跳，沟通过几次还被骂",
            "在网上发了普通内容，突然被大量恶评",
            "帮亲戚介绍工作，对方干不好反过来怨自己",
            "多年朋友升职后聚会只顾炫耀，自己又觉得小气",
            "下周要当着很多人汇报，一想就腿软",
            "看见耍滑的人过得很好，厚道的人总吃亏",
            "小时候欺负自己的人现在混得差，自己会暗暗高兴",
        ],
    },
    {
        "name": "欲望成瘾与现代科技",
        "scenes": [
            "明明有事，拿起手机刷短视频就到后半夜",
            "从买球玩一玩变成想翻本，已经输了很多",
            "一压力就狂吃甜食油炸，吃完后悔",
            "只有在游戏里觉得自己有用，关了电脑就空",
            "想把日子过干净，脑子里仍常冒出色情念头",
            "觉得朋友圈很假，还是会修图、摆拍、等赞",
            "旧衣服、纸箱、赠品堆满房间，一扔就心疼",
            "每天看大量坏消息，觉得世界马上要坏",
            "做什么决定都要先算命、抽牌，被说法牵着走",
            "平时脾气可以，一开车被加塞就想骂回去",
        ],
    },
    {
        "name": "比较嫉妒与自我价值",
        "scenes": [
            "同龄人已经买房，自己还在合租",
            "自己熬出来的方案，汇报时被别人拿走",
            "实验室别人灌水发文，自己做得很慢",
            "亲戚的孩子出国，饭桌上所有话都绕着他",
            "伴侣的前任看起来更优秀，自己总被拿去比",
            "很在意长相和身高，看见好看的人就泄气",
            "弟弟或妹妹更受父母宠，自己怎么做都像多余",
            "直播里给别人打赏的人很风光，自己只是看着",
            "旧同事离开单位后做生意赚了钱",
            "自己带过的学生后来超过了自己",
        ],
    },
    {
        "name": "禅修打坐与用功疑难",
        "scenes": [
            "一坐下脑子更乱，怀疑自己没有慧根",
            "坐不久就腿麻，或者直接打瞌睡",
            "听说有人顿悟，自己只想知道每天改一点有没有用",
            "有人让念佛，有人让参禅，不知道听谁",
            "通勤、加班、带孩子，抽不出一整段时间",
            "抄经拜佛很久，事情却没有好转，怀疑是不是没用",
            "听到善恶皆空，就不明白坏事还要不要负责",
            "听说禅不立文字，又不明白为什么还要读这么多经",
            "自己一遇责任就说随缘，分不清放下和逃避",
            "当众被人大声侮辱，不知道当场该怎么反应",
        ],
    },
    {
        "name": "因果命运与公平",
        "scenes": [
            "自己没做亏心事，灾祸却落在家里",
            "同样努力，有人靠家里轻轻松松，自己很慢",
            "孩子生了重病，家长一直怪自己前世或今生",
            "被说今年犯太岁，连正常办事都不敢",
            "给了乞丐钱，转头看见他去买烟酒",
            "作恶的人很长寿，善良的人走得很早",
            "一场意外之后，不知道该认命还是继续打算",
            "如果一切都是注定的，现在还要不要拼命",
            "看见放生的鱼马上被人下游捞走",
            "明显的坏事没有受到惩罚，不知道公道在哪",
        ],
    },
    {
        "name": "放下执着与日常修行",
        "scenes": [
            "道理都懂，那个人那件事还是一天想很多遍",
            "分开以后还是会看对方的社交动态",
            "辞职或转行的决定拖了半年，每天重想一遍",
            "家里的旧物明明没用，手放到一半又收回来",
            "对方已经道歉，自己嘴里说算了，心里还记着",
            "眼下工作家庭都还好，反而整天怕失去",
            "想吃素，应酬和家里人都不支持",
            "忙完一天只想躺着，静下来这件事总排到明天",
            "帮助别人慢慢变成指挥别人，对方已经不耐烦",
            "离开原来的岗位以后，还是忍不住管旧事",
        ],
    },
]


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def extract_json(text: str):
    text = strip_thinking(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(1))


def post_json(api_url: str, model: str, messages: List[dict], max_tokens: int, temperature: float) -> str:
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
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return strip_thinking(data["choices"][0]["message"]["content"])


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def card_for_chunk(api_url: str, model: str, chunk: dict) -> dict:
    prompt = (
        "你是佛典索引员。阅读下面经论片段，只输出一个 JSON 对象，不要解释。\n"
        '格式：{"白话":"50到80字现代汉语，说明这段在讲什么人间问题，不要引用古文",'
        '"标签":["3到5个具体生活场景，例如失业焦虑、失恋放不下、父母比较"],'
        '"原句":"从原文连续抄出最关键的一句，必须是原文里真实存在的子串"}\n\n'
        f"出处：{chunk['citation']}\n原文：{chunk['text_simp']}"
    )
    last_err = ""
    for _ in range(2):
        try:
            raw = post_json(
                api_url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=280,
                temperature=0.3,
            )
            obj = extract_json(raw)
            quote = str(obj.get("原句", "")).strip()
            vernacular = str(obj.get("白话", "")).strip()
            tags = obj.get("标签") or []
            if not isinstance(tags, list):
                tags = [str(tags)]
            tags = [str(t).strip() for t in tags if str(t).strip()][:5]
            if quote not in chunk["text_simp"]:
                quote = re.split(r"[。！？]", chunk["text_simp"])[0][:40]
            if len(vernacular) < 20:
                raise ValueError("白话过短")
            return {
                "chunk_id": chunk["chunk_id"],
                "sutra_id": chunk["sutra_id"],
                "白话": vernacular[:120],
                "标签": tags or ["生活烦恼"],
                "原句": quote,
                "ok": True,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(0.4)
    sentence = re.split(r"[。！？]", chunk["text_simp"])[0][:40]
    return {
        "chunk_id": chunk["chunk_id"],
        "sutra_id": chunk["sutra_id"],
        "白话": "这段在讲人遇到境界时如何看自己的心，不要把一时的境况认成全部。",
        "标签": ["执着", "焦虑", "日常烦恼"],
        "原句": sentence,
        "ok": False,
        "error": last_err[:200],
    }


def questions_for_scene(api_url: str, model: str, theme: str, scene: str, n: int) -> List[str]:
    prompt = (
        f"主题只有一个：「{theme}」。具体处境是：{scene}。\n"
        f"请写 {n} 条不同的施主提问，像真人坐在寺院里跟老和尚说话。\n"
        "要求：\n"
        "1. 每条 30 到 85 个字，第一人称，口语，可以带情绪。\n"
        "2. 每条至少写出两个具体细节，例如年纪、城市或乡镇、职业、家人、金额、时间、物件，而且这组细节不要跟同批其他条重复。\n"
        "3. 同一处境要换年龄、性别处境、贫富和激烈程度，不要改几个词就算新的一条。\n"
        "4. 不要佛学术语，不要“人生的意义是什么”这种没有情节的空话，不要写和尚的回答。\n"
        "5. 只输出 JSON 字符串数组。"
    )
    raw = post_json(
        api_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=2800,
        temperature=0.95,
    )
    data = extract_json(raw)
    if isinstance(data, dict):
        data = data.get("questions") or data.get("提问") or []
    out = []
    for item in data:
        q = str(item).strip().replace("\n", "")
        q = re.sub(r"^\d+[\.、\)]\s*", "", q)
        if 20 <= len(q) <= 100 and "阿弥陀佛" not in q and "善哉" not in q:
            out.append(q)
    return out


def card_for_parent(api_url: str, model: str, parent: dict) -> dict:
    snippet = parent["text_simp"][len(parent["citation"]) : len(parent["citation"]) + 560]
    prompt = (
        "你是佛典索引员。阅读下面经论片段，只输出一个 JSON 对象，不要解释。\n"
        '格式：{"白话":"40到70字现代汉语，说明这段在讲什么人间烦恼或修心法门，不要引用古文",'
        '"标签":["3到5个现代生活场景词，例如失业焦虑、执念放不下、打坐散乱"]}\n\n'
        f"出处：{parent['citation']}\n原文：{snippet}"
    )
    for _ in range(2):
        try:
            raw = post_json(
                api_url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=180,
                temperature=0.3,
            )
            obj = extract_json(raw)
            vernacular = str(obj.get("白话", "")).strip()
            tags = obj.get("标签") or []
            if not isinstance(tags, list):
                tags = [str(tags)]
            tags = [str(t).strip() for t in tags if str(t).strip()][:5]
            if len(vernacular) >= 16:
                return {
                    "parent_id": parent["parent_id"],
                    "sutra_id": parent["sutra_id"],
                    "白话": vernacular[:110],
                    "标签": tags or ["日常修心"],
                    "ok": True,
                }
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    return {
        "parent_id": parent["parent_id"],
        "sutra_id": parent["sutra_id"],
        "白话": f"《{parent['sutra_name']}》关于观照心念、化解执着与调伏烦恼的开示。",
        "标签": ["调伏烦恼", "放下执着", "日常修心"],
        "ok": False,
    }


def generate_cards(api_url: str, model: str, concurrency: int) -> None:
    from rag.paths import PARENTS_PATH

    children = load_jsonl(CHILDREN_PATH)
    parents = load_jsonl(PARENTS_PATH)
    done = {row["chunk_id"] for row in load_jsonl(CARDS_PATH)}
    missing_parents = []
    child_by_parent: Dict[str, List[dict]] = {}
    for c in children:
        if c["chunk_id"] not in done:
            child_by_parent.setdefault(c["parent_id"], []).append(c)
    for p in parents:
        if p["parent_id"] in child_by_parent:
            missing_parents.append(p)
    print(f"[cards] missing parents {len(missing_parents)} covering {sum(len(v) for v in child_by_parent.values())} children", flush=True)
    if not missing_parents:
        return

    # 中小部经 100% 逐 parent 生成；超大部经（大智度论/南北本涅槃）隔 1 取 1 并将白话卡共享给同卷紧邻块
    large_ids = {"T1509", "T0374", "T0375"}
    sampled: List[dict] = []
    neighbors: Dict[str, List[dict]] = {}
    last_sampled_pid: str = ""
    last_key = None
    for idx, p in enumerate(missing_parents):
        key = (p["sutra_id"], p["volume"])
        if p["sutra_id"] in large_ids and idx % 2 == 1 and key == last_key and last_sampled_pid:
            neighbors.setdefault(last_sampled_pid, []).append(p)
        else:
            sampled.append(p)
            last_sampled_pid = p["parent_id"]
            last_key = key

    print(f"[cards] llm requests {len(sampled)} (shared neighbors {sum(len(v) for v in neighbors.values())})", flush=True)
    with ThreadPoolExecutor(max_workers=min(concurrency, 28)) as pool:
        futures = {pool.submit(card_for_parent, api_url, model, p): p for p in sampled}
        from concurrent.futures import as_completed

        for i, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            pcard = fut.result()
            targets = [p] + neighbors.get(p["parent_id"], [])
            for tp in targets:
                for c in child_by_parent.get(tp["parent_id"], []):
                    quote = re.split(r"[。！？]", c["text_simp"])[0][:40]
                    append_jsonl(
                        CARDS_PATH,
                        {
                            "chunk_id": c["chunk_id"],
                            "sutra_id": c["sutra_id"],
                            "白话": pcard["白话"],
                            "标签": pcard["标签"],
                            "原句": quote,
                            "ok": pcard["ok"],
                        },
                    )
            if i % 100 == 0 or i == len(sampled):
                print(f"[cards] {i}/{len(sampled)} parent cards done", flush=True)


EXTRA_SCENES: Dict[str, List[str]] = {
    "人生意义与存在焦虑": [
        "夜班保安值完十二小时，清晨在地铁上睡着，醒来不知道这条线还要坐多少年",
        "婚礼办完第三天，人坐在新房里觉得以后的日子已经能一眼看到头",
        "科研项目结题聚餐，大家敬酒，自己却觉得这五年没有留下自己的名字",
        "带团导游旺季一天讲八趟同样的词，游客散去后广场上只剩自己",
    ],
    "婚恋与亲密关系": [
        "对方父母当面说门不当户不对，恋爱还继续，自己每次去家里都坐不住",
        "二婚对方带来一个读小学的孩子，孩子不叫自己，配偶让自己再忍忍",
        "恋爱里对方要看自己的手机定位，不给就吵到半夜",
        "分居半年还没办手续，一张房贷扣两个人，谁也不肯先搬",
    ],
    "职场金钱与生存": [
        "外卖站长每天罚款，电动车电瓶又被偷了，一天白跑",
        "医院实习没有工资，房租要向同学借，带教还让自己值夜班",
        "家里菜摊进货被压价，城管隔三岔五来一次，账永远对不平",
        "自由职业三个月没接到单，社保自己断缴，不敢跟伴侣说",
    ],
    "家庭父母与子女": [
        "父亲再婚后把老家房子过户给继母，自己过年回去连房间都没有",
        "高三的孩子要复读，配偶坚持再考一年，自己想让孩子先工作",
        "母亲老年痴呆后不认人，夜里敲自己的门，兄弟姐妹只在微信里出主意",
        "孩子在学校被孤立，回家把书包摔在地上，自己去找老师被挡在门外",
    ],
    "学业考试与竞争": [
        "司法考试过了客观题，主观题差两分，工作还得继续请假",
        "专升本录取了民办院校，学费一年两万，家里已经在借钱",
        "实验室仪器排队用，自己的数据被同门先写进开题报告",
        "体育生文化课差得远，教练说再补不上就退队",
    ],
    "生老病死与灾祸": [
        "母亲化疗掉光头发，自己在病房厕所里哭，出来还要笑着喂饭",
        "地震后家里房子裂了，人住在体育馆，不知道还能不能回去",
        "眼睛手术后左眼看不清，工作是开车，单位让自己自己想办法",
        "父亲在外地去世，自己赶回去只见到火化单，兄弟为墓地位置吵架",
    ],
    "人际冲突与恩怨": [
        "合租室友把公共电费用到自己头上，对质时对方把门锁换了",
        "家族群里被人点名说不孝，长辈跟着附和，自己退群又被骂",
        "同事在客户面前拆自己的台，回去还说是为了项目好",
        "多年邻居因为车位动手，现在楼道里遇见都不说话",
    ],
    "欲望成瘾与现代科技": [
        "直播打赏主播一个月工资，平台不给退，自己还想再充",
        "深夜反复打开前任的社交账号，明明知道对方已拉黑",
        "戒烟第四天，工地一闲下来手里就空，脾气变得很冲",
        "用生成工具写完方案被领导夸奖，自己从此不敢再自己写",
    ],
    "比较嫉妒与自我价值": [
        "战友转业进了电厂，自己还在跑运输，过年聚会只敢听",
        "妹妹嫁到省城，父母提起她就笑，提起自己就叹",
        "同一个导师的师弟先拿到教职，自己博后合同只剩半年",
        "短视频里老同学开了两家店，自己还在给别人看店",
    ],
    "禅修打坐与用功疑难": [
        "参加过一次日间禅修，回来第三天对孩子又吼，觉得自己是假的",
        "诵经时只记得自己在发音，不知道心里该放在哪里",
        "师父让数呼吸，数到十就忘，越怕忘越数乱",
        "看见别人闭眼掉泪说有感应，自己什么都没有，想退出共修",
    ],
    "因果命运与公平": [
        "同样醉驾，对方有人打招呼就撤了，自己被吊销驾照",
        "捐过款的学校后来查出账目不清，自己觉得善心被拿去换新闻",
        "村里修路占了自家半亩地，补偿给了村干部的亲戚",
        "病好了别人说是菩萨保佑，没好的时候没人这么说",
    ],
    "放下执着与日常修行": [
        "房子卖亏了二十万，合同已经签完，每天还在算那笔账",
        "道歉信写了三遍都没发，对方的号码还置顶在聊天列表",
        "决定不再管成年子女的工作，电话一来又帮着改简历",
        "把佛珠放在方向盘上，堵车时还是会骂前面的车",
    ],
}


def generate_questions(api_url: str, model: str, per_scene: int, concurrency: int) -> None:
    QUESTION_DIR.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    for row in load_jsonl(QUESTIONS_RAW):
        done_keys.add((row["theme"], row["scene"]))
    jobs = []
    for theme in THEMES:
        scenes = list(theme["scenes"]) + EXTRA_SCENES.get(str(theme["name"]), [])
        for scene in scenes:
            key = (str(theme["name"]), str(scene))
            if key not in done_keys:
                jobs.append(key)
    print(f"[questions] scenes todo {len(jobs)} / {sum(len(t['scenes']) for t in THEMES)}", flush=True)

    def _one(job):
        theme, scene = job
        try:
            qs = questions_for_scene(api_url, model, theme, scene, per_scene)
        except Exception as exc:  # noqa: BLE001
            print(f"[questions] fail {theme} / {scene[:20]}: {exc}", flush=True)
            qs = []
        return theme, scene, qs

    with ThreadPoolExecutor(max_workers=min(concurrency, 8)) as pool:
        futures = [pool.submit(_one, job) for job in jobs]
        total = 0
        for i, fut in enumerate(futures, 1):
            theme, scene, qs = fut.result()
            for idx, q in enumerate(qs, 1):
                append_jsonl(
                    QUESTIONS_RAW,
                    {
                        "qid": f"{theme}-{scene[:8]}-{idx:02d}-{int(time.time()*1000)%100000}",
                        "theme": theme,
                        "scene": scene,
                        "question": q,
                    },
                )
            total += len(qs)
            print(f"[questions] scene {i}/{len(futures)} +{len(qs)} total_new {total} | {theme}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--per_scene", type=int, default=32)
    parser.add_argument("--skip_cards", action="store_true")
    parser.add_argument("--skip_questions", action="store_true")
    args = parser.parse_args()
    apply_cpu_thread_limits(16)
    if not args.skip_cards:
        generate_cards(args.api_url, args.model, args.concurrency)
    if not args.skip_questions:
        generate_questions(args.api_url, args.model, args.per_scene, max(4, args.concurrency // 2))
    print("[done] contextual cards and raw questions", flush=True)


if __name__ == "__main__":
    main()
