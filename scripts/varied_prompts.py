"""Small synthetic negative control for continuation reuse, with no answer key."""

import random

PROMPTS = (
    "Describe how to fold a paper boat for a child.",
    "Write a paragraph about a lighthouse keeper with no sea in sight.",
    "Compare FIFO and LRU eviction on a small example.",
    "Provide a Python generator that merges two sorted integer streams.",
    "Turn a complaint about noisy elevators into a polite maintenance request.",
    "Propose a name and a three-line menu for a bakery in a museum.",
    "Illustrate the geometric meaning of the derivative of a function.",
    "Make up a short dialogue between a locksmith and a musician.",
    "Draft a project update explaining a delay in a database migration.",
    "How should a museum label describe an unknown artist?",
    "Sketch a C++17 class to represent a rectangular grid.",
    "Explain to a gardener how compost changes over the seasons.",
    "Suggest a practical way to mark library shelves for children.",
    "Outline a checklist for testing the accessibility of a signup page.",
    "What information belongs in a reproducible experiment log?",
    "Give an example of a function that is continuous but not differentiable.",
    "Translate into French and explain your choices: The workshop begins at sunset.",
    "Compose an invitation to a community swap meet on Saturday.",
    "Find the first five triangular numbers and explain the pattern.",
    "Show how to test a parser with an empty input and a trailing comma.",
    "Describe the difference between a shadow and a reflection.",
    "Write SQL for daily unique readers by country given a visits table.",
    "Invent an ending for a story about a missing train ticket.",
    "How can a team compare two implementations fairly on one machine?",
    "用比喻解释春天河水解冻的过程。",
    "给一间深夜书店写一段开场白。",
    "设计一个三人桌游的胜负判定规则。",
    "把‘会议时间临时调整’改写成一封简短通知。",
    "写一段 Python 代码统计列表中每个词的频率。",
    "如何判断二分查找的边界条件是否正确？",
    "列出整理一次徒步旅行相册的思路。",
    "说明为什么均值和中位数可能相差很大。",
    "给刚学画画的学生解释透视和消失点。",
    "写一首关于冬天车站的自由诗。",
    "如何用纸片演示勾股定理？",
    "请把这句话译成英文并解释语气。雨还没停，我们再等一会儿吧。",
    "拟一份校园广播节目的采访提纲。",
    "比较数组和链表在头部插入元素的开销。",
    "解释为什么缓存命中率高也可能遇到延迟尖峰。",
    "为一场小型摄影展起标题并说明理由。",
    "假设你经营一家二手唱片店，写出打烊前的独白。",
    "写一个 JavaScript 函数把秒数转换为时分秒。",
    "简述设计问卷时容易出现的选择偏差。",
    "你会怎样给旧照片做一个可以检索的目录？",
    "向中学生解释微观世界的扩散现象。",
    "设计一个小型菜园一周的观察记录表。",
    "给远程团队写一段代码评审的协作约定。",
    "用四个不同的形容词描述同一片黄昏的云。",
)


def prepare_varied(tokenizer, seed):
    from scripts.open_loop import arrivals

    questions = list(PROMPTS)
    random.Random(seed).shuffle(questions)
    starts = arrivals("even", 32, len(questions), seed)
    prompts = []
    for i, q in enumerate(questions):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
        )
        prompts.append({"ids": ids, "limit": 64, "rid": seed * 1000 + i, "at": starts[i]})
    return {"case": "varied", "seed": seed, "rate": 32, "kind": "even", "prompts": prompts}
