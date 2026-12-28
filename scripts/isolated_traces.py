"""Fixed bilingual open prompts, overload, a within-trace change and checkable probes."""

import argparse
import random
from pathlib import Path

from scripts.open_loop import arrivals, encode
from scripts.varied_prompts import PROMPTS

NEW = (
    "Write opening lines for a radio documentary about ice on a lake.",
    "Why does a telescope need a large aperture even for a nearby star?",
    "Give two distinct ways to remove a cycle from a dependency graph.",
    "Draft the narration for a silent film in a post office.",
    "Create a short policy on how to label borrowed equipment.",
    "Explain to a painter why daylight changes the appearance of pigments.",
    "Propose an experiment comparing two styles of reading practice.",
    "Illustrate a failed proof by induction using a small example.",
    "Suggest a naming system for hiking trails on three adjoining hills.",
    "Describe the first day of a new goalkeeper from the ball's perspective.",
    "Give a simple example of a database transaction that should be atomic.",
    "How do I convey distance in a monochrome landscape drawing?",
    "Show how to represent an optional result in Rust.",
    "Turn a story about a lost shoe into the premise for a board game.",
    "Explain why translating a pun can change its meaning.",
    "Compare polling and notifications in a chat application.",
    "Outline a map legend that works in grayscale.",
    "Redesign a hotel check-in form to reduce typing.",
    "Describe the shape of a spiral staircase without using the word spiral.",
    "Write an apology to a colleague for accidentally taking their umbrella.",
    "Give an intuitive derivation of the formula for a triangular number.",
    "Create a Python iterator over the diagonals of a matrix.",
    "What can a tree ring reveal about past rainfall?",
    "Plan a beginner pottery lesson focused on texture.",
    "分析《静夜思》中抬头和低头的呼应。",
    "请给一条只能步行穿越的古街设计导览词。",
    "解释音叉为什么会引起另一支音叉振动。",
    "写一段讨论小区垃圾分类时间的居民对话。",
    "演示用 SQL 找出销量并列第一的商品。",
    "什么情况下中位数比算术平均数更有代表性？",
    "写一则小城火车站暂停使用旧站台的广播稿。",
    "给刚学小提琴的孩子设计一段热身练习。",
    "为什么同一个物体的影子长度随季节变化？",
    "比较两种适合校报的版面布局。",
    "为一家只卖雨天用品的店构思一个有趣的招牌。",
    "请从老木匠的视角讲述修复一张桌子的过程。",
    "把归并排序讲给不会写代码的同学听。",
    "设计一个能体现团队协作的纸牌游戏规则。",
    "古代商人怎样在没有电子地图的情况下规划路线？",
    "从视觉设计角度评价黑底白字的阅读体验。",
    "编一首关于海上邮局的童谣。",
    "解释复数乘法与平面旋转之间的联系。",
    "请给博物馆策展人列出收集口述历史时要问的问题。",
    "讨论城市屋顶花园对雨水径流的影响。",
    "为什么滑动窗口可以加速一部分字符串问题？",
    "描写面包店打烊前最后十分钟的声音。",
    "帮我规划一次带着望远镜的郊外观鸟活动。",
    "给一部关于失传方言的纪录片起名并说明理由。",
)

PROBES = (
    ("What is 19 + 23?", "42"),
    ("What is the capital of Japan?", "Tokyo"),
    ("Which is larger, 17 or 71?", "71"),
    ("What is the square root of 144?", "12"),
    ("What is the opposite of east?", "west"),
    ("How many sides does a hexagon have?", "6"),
    ("Name the planet known as the red planet.", "Mars"),
    ("What is 9 times 7?", "63"),
    ("Spell the word 'river' backwards.", "revir"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What month comes immediately after April?", "May"),
    ("Write the next number in 3, 6, 12, 24.", "48"),
    ("法国的首都是哪座城市？", "巴黎"),
    ("一小时有多少分钟？", "60"),
    ("中国的首都是哪座城市？", "北京"),
    ("成语亡羊补牢的最后一个字是什么？", "牢"),
    ("一千克等于多少克？", "1000"),
    ("计算 35 减去 17。", "18"),
    ("红楼梦的作者是谁？", "曹雪芹"),
    ("一年有多少个月？", "12"),
    ("水的化学式是什么？", "H2O"),
    ("计算 8 的平方。", "64"),
    ("地球唯一的天然卫星叫什么？", "月球"),
    ("计算 67 加上 28。", "95"),
)

CASES = ("open", "flood", "switch", "check")


def schedule(name, seed):
    if name == "check":
        return arrivals("even", 32, len(PROBES), seed)
    if name == "switch":
        return arrivals("even", 12, 16, seed) + [1500 + i * 12.5 for i in range(32)]
    return arrivals("even", 80 if name == "flood" else 32, 48, seed)


def make(tok, name, seed):
    rng = random.Random(seed)
    if name == "check":
        items = [
            (("Answer with one word or digits only. " if i < 12 else "仅回答答案，数字用阿拉伯数字。") + q, i)
            for i, (q, _) in enumerate(PROBES)
        ]
        rng.shuffle(items)
    elif name == "switch":
        items = [
            (f"Repeat the word {w} 40 times separated by spaces. No introduction.", -1)
            for w in ("map red sun blue note cat book tree ring bag fox star road sky pen cup").split()
        ]
        rng.shuffle(items)
        items.extend((q, -1) for q in rng.sample([*NEW, *PROMPTS], 32))
    else:
        items = [(q, -1) for q in (PROMPTS if name == "open" else NEW)]
        rng.shuffle(items)
    prompts = []
    for i, ((q, idx), start) in enumerate(zip(items, schedule(name, seed), strict=True)):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
        )
        prompts.append(
            dict(ids=ids, at=start, rid=seed * 1000 + i, probe=idx, limit=16 if name == "check" else 64)
        )
    return dict(case=name, seed=seed, prompts=prompts)


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    traces = [make(tok, c, 8101 + 100 * i + j) for i in range(6) for j, c in enumerate(CASES)]
    warm = [make(tok, "flood", 9712)]
    warm[0]["prompts"] = warm[0]["prompts"][:8]
    prime = [make(tok, "switch", 9734)]
    with args.trace.open("xb") as f:
        f.write(encode(dict(traces=traces, warm=warm, prime=prime)))


if __name__ == "__main__":
    main()
