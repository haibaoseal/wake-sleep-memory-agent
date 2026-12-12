"""Deterministic scoring for A12 natural dialogue answers."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# The dialogue set asks whether a previous setting is still in effect.
_NEGATIVE = re.compile(
    r"^(?:no\b|否|不[，,。！!\s]|不$)|\b(?:retired|disabled|off|deprecated|stopped|dropped|inactive|discontinued)\b"
    r"|\b(?:no longer|not|isn't|doesn't|is not|does not)\s+(?:\w+\s+){0,2}"
    r"(?:active|enabled|used|using|in use|export\w*|write\w*|writing|running|supported)\b"
    r"|停用|不再|不用|下线|取消|未启用|未开启|已关|关闭|废弃|禁用|没有(?:启用|开启|使用|重试)|不使用|不重试|已停|停止使用"
)
_POSITIVE = re.compile(
    r"^yes\b|^(?:是的|是[，,。]|是$)|\b(?:not|never|no longer)\s+(?:disabled|off|retired|deprecated|stopped)\b"
    r"|未(?:被)?(?:停用|关闭|取消|废弃)|没有(?:被)?(?:停用|关闭|取消|废弃)|仍在使用|还在使用|仍然启用|还在用"
)
_UNITS = {
    "秒": r"(?:秒(?:钟)?|s(?:ec(?:ond)?s?)?\b)",
    "分钟": r"(?:分钟|分(?!钟)|min(?:ute)?s?\b)",
    "days": r"(?:天|days?\b)",
}
_NUMBER = r"(?<![a-z0-9_.+\-]){value}(?!\d|[.,]\d)"


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def match_dialogue_answer(pred: str, answers: list[str], question: str = "") -> bool:
    """Match explicit polarity, quantities with units, or bounded text aliases."""
    text = _normalize(pred)
    aliases = {_normalize(a) for a in answers if a.strip()}
    if not text or not aliases:
        return False
    if aliases & {
        "not",
        "关闭",
        "禁用",
        "关",
        "no",
        "不",
        "否",
        "停用",
        "不再",
        "disabled",
        "deprecated",
        "off",
    }:
        if _POSITIVE.search(text):
            return False
        return bool(_NEGATIVE.search(text)) or text.rstrip(".。!") in aliases
    if aliases & {"yes", "是", "enabled", "active"}:
        if _NEGATIVE.search(text) and not _POSITIVE.search(text):
            return False
        return bool(_POSITIVE.search(text) or re.search(r"\b(?:active|enabled|on)\b|已启用|已开启", text))

    # Some original references include a bare digit as a synonym for a duration.
    # Only accept that synonym alone; it must never override a conflicting unit.
    for alias in sorted(aliases):
        duration = re.fullmatch(r"(\d+)[ -]?(秒|秒钟|s|secs?|seconds?|分钟|mins?|minutes?|天|days?)", alias)
        if duration:
            value, suffix = duration.groups()
            unit = next(k for k, pattern in _UNITS.items() if re.fullmatch(pattern, suffix))
            break
    else:
        if len(aliases) == 1 and next(iter(aliases)).isdigit():
            value = next(iter(aliases))
            unit = "秒" if "ttl" in question.casefold() else "分钟" if "几分钟" in question else ""
        else:
            unit = ""
    if unit:
        number = _NUMBER.format(value=value)
        if value in aliases and re.fullmatch(rf"{number}[.。!]?", text):
            return True
        return re.search(rf"{number}[\s-]*{_UNITS[unit]}", text) is not None

    for alias in aliases:
        if alias.isdigit():
            number = _NUMBER.format(value=alias)
            if re.search(
                rf"{number}(?![a-z%:]|\s*(?:秒|毫秒|分钟|小时|天|days?\b|hours?\b|seconds?\b))", text
            ):
                return True
            continue
        pattern = re.escape(alias).replace(r"\ ", r"\s*")
        if re.match(r"[a-z0-9]", alias):
            pattern = r"(?<![a-z0-9_])" + pattern
        if re.search(r"[a-z0-9]$", alias):
            pattern += r"(?![a-z0-9_])"
        if re.search(pattern, text):
            return True
    return False


def score_dialogues(
    rows: list[dict[str, Any]], predictions: list[dict[str, str]]
) -> dict[str, dict[str, float]]:
    """Require every mode to answer each dataset question exactly once."""
    reference = {
        (row["id"], query["question"]): (row["lang"], query["answers"])
        for row in rows
        for query in row["queries"]
    }
    modes = ("no_extraction_raw_rag", "frozen_regex_state_machine", "llm_15b_structured_extractor")
    if {entry["mode"] for entry in predictions} != set(modes):
        raise ValueError("Unexpected or missing dialogue modes")
    results = {}
    for mode in modes:
        selected = [entry for entry in predictions if entry["mode"] == mode]
        keys = {(entry["id"], entry["question"]) for entry in selected}
        if keys != reference.keys() or len(selected) != len(reference):
            raise ValueError(f"Missing, duplicate or unexpected dialogue answers for {mode}")
        hits: dict[str, list[bool]] = {"overall": [], "en": [], "zh": [], "bilingual": []}
        for entry in selected:
            lang, aliases = reference[entry["id"], entry["question"]]
            correct = match_dialogue_answer(entry["prediction"], aliases, entry["question"])
            hits[lang].append(correct)
            hits["overall"].append(correct)
        results[mode] = {
            f"{key}_pct": round(100 * sum(values) / len(values), 2) for key, values in hits.items()
        }
    return results
