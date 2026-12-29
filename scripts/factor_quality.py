"""Calibrate one causal-evidence threshold on the preceding study, outside timed trials."""

import argparse
import json
from pathlib import Path

from scripts.open_loop import digest, encode
from scripts.report_open_loop import require

# A second contrast emphasizes the mechanism, beyond the earlier subject-level claim.
PAIRS = (
    ("Retrying the return inflated the recorded total.", "Two separate copies were returned."),
    (
        "The map lagged behind the shuttle because updates were periodic.",
        "At 12:04 the vehicle was still parked at the depot.",
    ),
    ("Expired checkout holds freed existing seats.", "The hall gained seats by expanding its capacity."),
    ("The rack obstructed the oven door during the inspection.", "The later trays arrived unprepared."),
    ("Printing the preview caused the fine lines to disappear.", "The original image was already blurry."),
    (
        "The interval between readings let the short sound escape detection.",
        "The drum was too quiet to hear.",
    ),
    (
        "The entire order waited because all parts had to be packed together.",
        "The shipment could depart without the custom part.",
    ),
    ("Merging two volunteers under one nickname reduced the count.", "Only one person used the name Sun."),
    (
        "The tool interpreted a centimetre count as metres.",
        "The conversion to metres had already been performed.",
    ),
    ("The unusually long visit skewed the mean upward.", "Most visitors stayed all day."),
    ("A missing observation was shown as dryness.", "The zero was a measurement of genuinely dry soil."),
    (
        "Only surveying buyers biased the satisfaction results.",
        "The survey included people who left without buying.",
    ),
    ("每个访客对应的多张票联被当成多个人。", "实际人数比票联统计的人数多。"),
    ("旧导览册无法同步更新场馆地址。", "导览册先于官网改成了新地址。"),
    ("分队规则使空闲窗口不能分担长队。", "旅客可以随时换到别的队伍。"),
    ("只数成熟的果实会漏掉晚熟的果实。", "北坡所有果子都已成熟。"),
    ("远处的录音机录到更多掌声，干扰了台词。", "远处的机器比领夹麦克风更靠近演员。"),
    ("丢失前导零后，条码与原始字符串不再相同。", "系统忽略条码开头的零。"),
    ("门禁按标准时间计时，所以记录比教室钟显示的时间早。", "门禁记录比实际标准时间早五分钟。"),
    ("箭头与背景的对比度下降，使行人难以看清方向。", "黑色标题比黄色箭头更难看清。"),
    ("流入量与流出量相抵，水位因此保持稳定。", "进水量大于排水量。"),
    ("等权平均忽略了各分店销量的差异。", "两家店的销量相等。"),
    ("相机重置日期使新照片被当成旧照片排序。", "后拍的照片记录了更晚的日期。"),
    ("只加成品长度会漏算每一刀损失的纸。", "裁切时不会浪费纸张。"),
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "reports/perf/factor_fit.json"
GRID = tuple(range(0, 801, 50))


def evidence(scores):
    _, _, s, f, a, b = scores
    return round((s - f + a - b) * 500)


def prediction(scores, cutoff):
    return scores[0] > scores[1] and evidence(scores) >= cutoff


def legacy(scores):
    return scores[0] > scores[1] and scores[2] >= 0.5 > scores[3]


def confusion(pairs):
    pairs = list(pairs)
    tp = sum(p and y for p, y in pairs)
    fp = sum(p and not y for p, y in pairs)
    pos = sum(y for _, y in pairs)
    neg = len(pairs) - pos
    return dict(
        tp=tp,
        fp=fp,
        fn=pos - tp,
        tn=neg - fp,
        balanced=round(0.5 * (tp / pos + 1 - fp / neg), 6) if pos and neg else None,
    )


def choose(rows):
    def rank(c):
        v = confusion((prediction(d["scores"], c), d["correct"]) for d in rows)
        return v["balanced"], -v["fp"], c

    return max(GRID, key=rank)


def summarize(rows):
    require(
        len(rows) == 48 and sorted(d["topic"] for d in rows) == sorted(list(range(24)) * 2),
        "development subjects",
    )
    # Six disjoint groups, both languages held out in each fold.
    thresholds = [choose([r for r in rows if r["topic"] % 6 != fold]) for fold in range(6)]
    final = choose(rows)
    return dict(
        cutoff=final,
        fold_cutoffs=thresholds,
        old=confusion((legacy(d["scores"]), d["correct"]) for d in rows),
        held_out=confusion((prediction(d["scores"], thresholds[d["topic"] % 6]), d["correct"]) for d in rows),
        fit=confusion((prediction(d["scores"], final), d["correct"]) for d in rows),
    )


def prior():
    from scripts.stable_sample import sample

    study = json.loads((DEFAULT.parent / "stable.json").read_bytes())
    labels = json.loads((DEFAULT.parent / "stable_labels.json").read_bytes())
    for code, arm, seed, j, _, topic, _ in sample(study["windows"]):
        yield code, arm, seed, j, topic, labels["output"][code], int(labels["labels"][code][0])


def validate(data):
    require(data["hypotheses"] == digest(PAIRS), "contrast definitions")
    for item, (code, _, _, _, topic, sha, y) in zip(data["rows"], prior(), strict=True):
        require(
            (item["code"], item["topic"], item["hash"], item["correct"]) == (code, topic, sha, y),
            "prior mismatch",
        )
        require(len(item["scores"]) == 6 and all(0 <= p <= 1 for p in item["scores"][2:]), "NLI range")
    summary = summarize(data["rows"])
    require(data["summary"] == summary, "fit mismatch")
    return summary


def generate(a):
    import time

    from scripts.factor_driver import FactorJudge

    evaluator = FactorJudge(a, None)
    rows = []
    for code, arm, seed, j, topic, sha, y in prior():
        trial = json.loads((a.previous / "raw" / f"{arm}-stable-{seed}.json").read_bytes())
        ids = trial["rows"][j]["out"]
        require(digest(ids) == sha, "answer changed")
        scores = evaluator.score(time.monotonic(), topic, ids)["scores"]
        rows.append(dict(code=code, topic=topic, hash=sha, correct=y, scores=scores))
    return dict(rows=rows, hypotheses=digest(PAIRS), summary=summarize(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "e5", "nli", "previous"):
        ap.add_argument("--" + key, type=Path)
    ap.add_argument("--fit", type=Path, default=DEFAULT)
    a = ap.parse_args()
    data = generate(a) if a.previous else json.loads(a.fit.read_bytes())
    print(json.dumps(validate(data), indent=2))
    if a.previous:
        with a.fit.open("xb") as f:
            f.write(encode(data) + b"\n")


if __name__ == "__main__":
    main()
