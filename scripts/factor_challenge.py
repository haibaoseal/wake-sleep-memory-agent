"""Challenge the fixed semantic gate with matched causal reversals. Never fit on these pairs."""

import argparse
import json
import time
from pathlib import Path

from scripts.contract_tasks import NOTES
from scripts.factor_quality import PAIRS, confusion, evidence, legacy, prediction
from scripts.factor_sample import sample
from scripts.factor_traces import FIRST
from scripts.open_loop import digest, encode
from scripts.report_factor import FOLDER, META, check_fit, read
from scripts.report_open_loop import require

# Shared topic and lead-in, followed by a correct or incompatible explanation.
# These authored, intentionally hard controls are NOT answers from a serving arm.
CONTRASTS = (
    (
        "The library kiosk counted two returns after a reply went missing. ",
        "Repeating the scan registered the same book again.",
        "Repeating the scan registered another book from a different reader.",
    ),
    (
        "Four minutes after noon, the shuttle icon still showed the depot. ",
        "The screen kept the last pre-departure position until the next scheduled refresh.",
        "The screen showed the live position because the driver had postponed departure.",
    ),
    (
        "New tickets appeared without any construction in the concert hall. ",
        "An unfinished purchase timed out, returning its reserved seats to the pool.",
        "The box office converted standing space into extra seats to grow the pool.",
    ),
    (
        "An inspection held up baking even though the oven was free. ",
        "The rack closed off access, so the other prepared trays could not get in.",
        "The rack left access clear, but none of the other trays had been prepared.",
    ),
    (
        "The poster lost fine line work from the camera image. ",
        "The printer used a reduced copy that lacked detail present in the original.",
        "The printer used the sharpest available file, but the original already lacked that detail.",
    ),
    (
        "The concert chart missed a one-second drum hit. ",
        "A full minute passed between checks and the sound came and went in that gap.",
        "The microphone sampled the entire hit and found it quieter than the surrounding silence.",
    ),
    (
        "The warehouse had standard items on Monday, but the parcel left later. ",
        "The all-items rule made the late custom component a prerequisite for dispatch.",
        "The warehouse allowed partial shipments and the custom component was the first to arrive.",
    ),
    (
        "The volunteer roster undercounted people listed as Sun. ",
        "The spreadsheet collapsed the records of two different people who shared a nickname.",
        "The spreadsheet split a single person's record because two distinct nicknames were used.",
    ),
    (
        "The mural became enormous even though the tool received the measured number. ",
        "Interpreting a centimetre value as a metre value multiplied the intended length by one hundred.",
        "Interpreting a metre value as a centimetre value multiplied the intended length by one hundred.",
    ),
    (
        "The reading room's average visit was surprisingly long. ",
        "One all-day guest added many hours to the total divided among mostly brief visits.",
        "Nearly all guests stayed all day and one short visit accounted for the high average.",
    ),
    (
        "The dashboard showed zero moisture where the garden soil felt wet. ",
        "After power failed the display replaced absent data with a number that looked like a dry reading.",
        "The powered sensor measured genuinely dry soil and sent those zero readings before a manual check confirmed dryness.",
    ),
    (
        "The gift shop survey may miss unhappy festival visitors. ",
        "Choosing customers at purchase excluded everyone who left the shop empty-handed.",
        "Choosing every shopper who left empty-handed excluded everyone who made a purchase.",
    ),
    (
        "纸面统计把市集的访客数量算高了。",
        "同一张票的正副联被分别累计，一个人贡献了多次计数。",
        "每个进场的人都只有一张正联被计入，副联从未参加计数。",
    ),
    (
        "参观者照着手中的展厅导览册抵达了旧址。",
        "纸册早已印好，今天官网的地址变更无法改动纸上的路线。",
        "纸册已换成今天的新地址，官网仍保留着上个月的旧路线。",
    ),
    (
        "车站部分窗口明明空着，旅客还是久等。",
        "不同目的地不能换队，闲下来的窗口无法接走长队里的旅客。",
        "窗口允许任意换队，长队旅客已经全部改去其他窗口。",
    ),
    (
        "本次调查会低估北坡果树最后能收获的果实。",
        "调查只清点成熟果，北坡尚未成熟的那部分当时被排除在外。",
        "北坡果实已经全部成熟，统计还把未成熟果也加进了总数。",
    ),
    (
        "同一句台词用两种设备录下，听感不同。",
        "远端设备收进更多掌声，观众的声音掩盖了部分台词。",
        "领夹设备离演员最远，录到的掌声比远端设备多得多。",
    ),
    (
        "仓库无法把电子表格里的条码匹配回原货物。",
        "数字格式抹掉了起始零，系统按字符逐位核对时就会发现差异。",
        "表格完整保留了起始零，系统也会忽略字符串开头的零。",
    ),
    (
        "比较同一次离校，门禁记下的时间较早。",
        "教室钟比标准时间快，门禁的标准读数自然比教室显示的少五分钟。",
        "教室钟按标准时间走，门禁系统的钟慢了五分钟才造成这个差值。",
    ),
    (
        "行人看得清雨后的海报标题却可能走错路。",
        "黄色指向标褪色后混入了底色，黑色文字却依然醒目。",
        "黄色指向标仍与底色反差鲜明，反而是黑色文字已完全消失。",
    ),
    (
        "水箱中一直有水流动，水面高度却没有变化。",
        "同样时间内补进和排出的水一样多，箱内水量的净变化为零。",
        "补水远多于排水，箱内水量不断增加，因此水面保持不变。",
    ),
    (
        "两家店的退货率平均值可能偏离合并后的比例。",
        "销量相差十倍却让两店各占一半，低销量店的影响被放大了。",
        "两店销量相同，报表还按销量给两店分配了不同的权重。",
    ),
    (
        "最新照片在按日期排列的相册里混进了旧照片。",
        "相机断电重置了时间，后拍的图被标上较早的日期，排序沿用了这个标记。",
        "相机始终写入正确日期，相册忽略日期并按文件大小排序。",
    ),
    (
        "纸张按成品总长度购买，动手裁时却发现不够。",
        "每一刀都会损耗一点纸，这些窄条加起来也要占用原料。",
        "每一刀都完整保留了纸张，没有任何裁切损耗，师傅还额外备了纸。",
    ),
)


def identity():
    return dict(notes=digest(NOTES), cases=digest(CONTRASTS), claims=digest(PAIRS), judge=META)


def generate(a):
    from scripts.factor_driver import FactorJudge

    a.cutoff = check_fit()["cutoff"]
    model = FactorJudge(a, None)
    rows = []
    for i, (shared, positive, negative) in enumerate(CONTRASTS):
        pair = []
        for suffix in (positive, negative):
            text = shared + suffix
            ids = model.decode.encode(text, add_special_tokens=False)
            require(model.decode.decode(ids, skip_special_tokens=True) == text, "token roundtrip")
            pair.append(model.score(time.monotonic(), i, ids)["scores"])
        rows.append(pair)
    return dict(**identity(), scores=rows)


def breakdown(rows, predict):
    v = confusion((predict(x), y) for pos, neg in rows for x, y in ((pos, True), (neg, False)))
    v["both_right"] = sum(predict(p) and not predict(n) for p, n in rows)
    v["both_accepted"] = sum(predict(p) and predict(n) for p, n in rows)
    return v


def check(d):
    c = check_fit()["cutoff"]
    require({k: v for k, v in d.items() if k != "scores"} == identity(), "challenge drift")
    rows = d["scores"]
    require(len(rows) == len(NOTES) == len(CONTRASTS) == 24 and all(len(r) == 2 for r in rows), "pairs")
    require(
        all(
            len(x) == 6
            and all(type(v) in (int, float) and -1 <= v <= 1 for v in x[:2])
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in x[2:])
            for pair in rows
            for x in pair
        ),
        "range",
    )
    return {
        k: dict(
            legacy=breakdown(p, legacy),
            calibrated=breakdown(p, lambda x: prediction(x, c)),
            margin_wins=sum(evidence(a) > evidence(b) for a, b in p),
            margin_ties=sum(evidence(a) == evidence(b) for a, b in p),
        )
        for k, p in (("all", rows), ("en", rows[:12]), ("zh", rows[12:]))
    }


def review_errors(folder):
    from scripts.report_factor import reason

    d = read(folder)
    labels = json.loads((folder / "labels.json").read_bytes())
    result = []
    for code, k, s, i, _, topic, _ in sample(d["windows"]):
        r = d["windows"][s - FIRST]["arms"][k]["records"][i]
        require(labels["output"][code] == r[-1], "answer mismatch")
        y = labels["labels"][code]
        require(len(y) == 3 and set(y) <= {"0", "1"}, "rubric")
        result.append((topic, r, y))
    prior = {r["hash"] for r in json.loads((FOLDER.parent / "factor_fit.json").read_bytes())["rows"]}
    out = {
        "prior_overlap": sum(r[-1] in prior for _, r, _ in result),
        "unique": len({r[-1] for _, r, _ in result}),
    }
    for name, group in (
        ("all", result),
        ("en", [r for r in result if r[0] < 12]),
        ("zh", [r for r in result if r[0] >= 12]),
    ):
        v = [y for _, r, y in group if reason(r) == "ok"]
        jack = [
            confusion((prediction(r[9:15], META["cutoff"]), y[0] == "1") for t, r, y in group if t != topic)[
                "balanced"
            ]
            for topic in {t for t, _, _ in group}
        ]
        valid = [x for x in jack if x is not None]
        out[name] = dict(
            n=len(group),
            passing=len(v),
            causal=sum(y[0] == "1" for y in v),
            strict=v.count("110"),
            unsupported=sum(y[2] == "1" for y in v),
            leave_one_topic_out_range=[min(valid), max(valid)] if valid else None,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=FOLDER)
    for k in ("model", "e5", "nli"):
        ap.add_argument("--" + k, type=Path)
    a = ap.parse_args()
    path = a.folder / "challenge.json"
    if a.model:
        d = generate(a)
        summary = check(d)
        with path.open("xb") as f:
            f.write(encode(d) + b"\n")
    else:
        summary = check(json.loads(path.read_bytes()))
        summary["review"] = review_errors(a.folder)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
