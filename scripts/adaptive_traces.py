"""Generate disjoint, deterministic load traces. There is no answer bank."""

import argparse
import random
from pathlib import Path

from scripts.open_loop import arrivals, encode, prepare
from scripts.varied_prompts import prepare_varied

CASES = ("varied", "saturation", "fresh", "shift")
TOPICS = (
    ("a ceramics studio", "陶艺工作室"),
    ("an urban wetland", "城市湿地"),
    ("an elevator", "电梯"),
    ("a bakery", "烘焙房"),
    ("a theatre", "剧院"),
    ("a chess club", "国际象棋社"),
    ("a small library", "小型图书馆"),
    ("a rowing team", "赛艇队"),
    ("a photo archive", "照片档案馆"),
    ("a desert campsite", "沙漠营地"),
    ("a public radio station", "公共电台"),
    ("a river ferry", "渡轮"),
    ("a neighborhood cafe", "社区咖啡馆"),
    ("a printing press", "印刷厂"),
    ("a piano shop", "钢琴店"),
    ("a bicycle workshop", "自行车修理店"),
    ("a roof garden", "屋顶花园"),
    ("a weather station", "气象站"),
    ("a puppet show", "木偶戏剧团"),
    ("a robotics class", "机器人课堂"),
    ("a train station", "火车站"),
    ("a kite festival", "风筝节"),
    ("a dance school", "舞蹈学校"),
    ("a youth orchestra", "青年乐团"),
)
TASKS = (
    (
        "Draft a welcome message for a new group of {n} people at {t}.",
        "为第一次来到{t}的{n}个人写一封欢迎信。",
    ),
    (
        "Sketch a Python utility to track {n} bookings for {t}.",
        "用 Python 给{t}写一个管理{n}笔预约的小程序。",
    ),
    ("Write {n} short lines of dialogue set at {t}.", "写一段发生在{t}的对话，总共{n}句。"),
    (
        "Suggest an illustrated guide for children aged {n} visiting {t}.",
        "如何为参观{t}的{n}岁小朋友设计图文手册？",
    ),
    ("Show how {t} could teach fractions with {n} objects.", "如何在{t}用{n}件物品讲解分数？"),
    (
        "Describe a queue with {n} visitors at {t} using a mathematical model.",
        "用一个数学模型描述在{t}排队的{n}名访客。",
    ),
    ("Design a {n} minute soundscape for {t}.", "为{t}设计一段{n}分钟的环境音。"),
    (
        "Imagine a time capsule found at {t} after {n} decades.",
        "想象{n}0年后在{t}发现了时间胶囊，里面会有什么？",
    ),
    ("Plan a {n}-day volunteer schedule for {t}.", "给{t}排一份为期{n}天的志愿者日程。"),
    ("Create a SQL schema for {n} events at {t}.", "为{t}的{n}场活动设计 SQL 数据表。"),
    ("Give {n} ideas to reduce paper waste at {t}.", "提出{n}个减少{t}纸张浪费的办法。"),
    (
        "Write an interview with an employee who spent {n} years at {t}.",
        "采访一位在{t}工作了{n}年的员工，写出采访内容。",
    ),
)


def schedule(case, seed):
    if case == "shift":
        return arrivals("even", 80, 32, seed) + [1500 + x for x in arrivals("even", 32, 32, seed)]
    return arrivals("even", 80 if case == "saturation" else 32, 48, seed)


def fresh(tok, seed, block):
    order = list(range(len(TOPICS) * len(TASKS)))
    random.Random(271828).shuffle(order)
    pairs = order[block * 48 : (block + 1) * 48]
    langs = [0, 1] * 24
    rng = random.Random(seed)
    rng.shuffle(langs)
    rows = []
    for i, (p, lang) in enumerate(zip(pairs, langs, strict=True)):
        task, topic = divmod(p, len(TOPICS))
        question = TASKS[task][lang].format(t=TOPICS[topic][lang], n=rng.randint(5, 12))
        ids = tok.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True
        )
        rows.append({"ids": ids, "limit": 64, "rid": seed * 1000 + i, "at": i * 31.25})
    return {"case": "fresh", "seed": seed, "rate": 32, "kind": "even", "prompts": rows}


def make(tok, case, seed, block):
    if case == "varied":
        return prepare_varied(tok, seed)
    if case == "saturation":
        return prepare(tok, case, seed, 48)
    if case == "fresh":
        return fresh(tok, seed, block)
    rows = prepare(tok, "saturation", seed, 32)["prompts"] + prepare_varied(tok, seed)["prompts"][:32]
    for i, (row, t) in enumerate(zip(rows, schedule(case, seed), strict=True)):
        row.update(rid=seed * 1000 + i, at=t)
    return {"case": "shift", "seed": seed, "kind": "two_phase", "prompts": rows}


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = {
        "traces": [make(tok, case, 7101 + 100 * i + j, i) for i in range(6) for j, case in enumerate(CASES)],
        "warm": [
            prepare(tok, case, 9010 + i, 8)
            for i, case in enumerate(("shared", "burst", "saturation", "long"))
        ],
        "prime": [make(tok, "saturation", 9323, 0), prepare(tok, "long", 9366, 24)],
    }
    with args.trace.open("xb") as f:
        f.write(encode(data))


if __name__ == "__main__":
    main()
