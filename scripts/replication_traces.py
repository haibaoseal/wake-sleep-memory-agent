"""Prospective replication. Same fresh prompt order at both rates per pair."""

import argparse
import random
from pathlib import Path

from scripts.isolated_traces import NEW, PROBES, make, schedule
from scripts.open_loop import encode
from scripts.varied_prompts import PROMPTS

HELD = (
    "What is the difference between pitch and timbre in orchestral music?",
    "Describe the process of collecting maple syrup in early spring.",
    "Write pseudocode for a stable partition of an array.",
    "Invent a farewell speech by a retiring circus acrobat.",
    "How do the moons of Jupiter appear through binoculars?",
    "Explain to an apprentice why dovetail joints hold together.",
    "Suggest a workflow for restoring an old family photograph.",
    "How would you design a pocket guide for recognizing clouds?",
    "Write the opening of a mystery about a telephone that only receives calls on Sundays.",
    "Give an example of survivorship bias outside of finance.",
    "Use a short SQL example to show how left joins treat missing values.",
    "A city is replacing parking spaces with small public gardens. Summarize the tradeoffs.",
    "Describe a staircase through the eyes of a toddler.",
    "How can a choir rehearse rhythm without singing any notes?",
    "What is a witness in the context of a mathematical existence proof?",
    "Explain why some snow looks blue when viewed from inside a cave.",
    "Draft a memo for a team adopting pair programming for the first time.",
    "How does a bridge expansion joint accommodate changing temperatures?",
    "Suggest a simple test of a CSV parser handling quoted fields.",
    "Create a tiny travelling exhibit about the invention of paper.",
    "Describe an imaginary fruit with no direct reference to its color.",
    "Discuss when to choose depth first traversal over breadth first traversal.",
    "What can a reader infer from a novel that begins in the middle of a conversation?",
    "Write a Perl example that counts lines containing a given substring.",
    "用常见的厨房器具解释杠杆原理。",
    "为一位突然听懂了鸟语的邮差设计一个故事结局。",
    "解释浮点加法为什么可能不满足结合律。",
    "设计一份适合听障观众参观水族馆的导览方案。",
    "以村庄的老井为主角，写一段第一人称回忆。",
    "客观评价地铁车厢内设置静音区的利弊。",
    "请用生活中的例子讲清楚反证法的逻辑。",
    "介绍一次小型独立书展需要怎样布置展位。",
    "如何用 Python 合并两个有重叠区间的日程表？",
    "用简洁的语言说明指南针在南半球能否使用。",
    "从细节入手描写一场乒乓球决赛的最后一分。",
    "从节奏的角度比较五言诗与七言诗。",
    "设计一场只使用自然光的室内摄影练习。",
    "给刚认识坐标轴的学生介绍距离公式。",
    "咖啡冲煮中的水温如何影响风味？",
    "整理一份面向小团队的会议纪要写作规范。",
    "为流浪猫救助站构思一部公益短片的分镜。",
    "设计一个可以说明地球自转方向的小实验。",
    "举例区分编译时错误和运行时错误。",
    "请从音效师的视角描述一艘帆船离岸。",
    "概括中国古典园林中借景的手法。",
    "帮我设计一次观察昆虫活动的周末自然笔记。",
    "为什么在电梯中有时感觉自己的体重发生了变化？",
    "给一款能自动记录阅读进度的书签写使用说明。",
)


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    assert len(set(HELD)) == 48 and not set(HELD).intersection(NEW + PROMPTS)
    assert len(PROBES) == 24
    trials = []
    for round_idx in range(6):
        ref = 9101 + round_idx * 100
        ordered = list(HELD)
        random.Random(ref).shuffle(ordered)
        for off, name in enumerate(("open", "flood")):
            seed = ref + off
            starts = schedule(name, seed)
            prompts = []
            for i, q in enumerate(ordered):
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
                )
                prompts.append(dict(ids=ids, at=starts[i], rid=seed * 1000 + i, probe=-1, limit=64))
            trials.append(dict(case=name, seed=seed, prompts=prompts))
        # Unchanged sentinel questions are repeated to retain a comparable scoring rule.
        trials.append(make(tok, "check", ref + 2))
    warm = make(tok, "open", 9891)
    warm["prompts"] = warm["prompts"][:8]
    with args.trace.open("xb") as f:
        f.write(encode(dict(traces=trials, warm=[warm], prime=[make(tok, "switch", 9894)])))


if __name__ == "__main__":
    main()
