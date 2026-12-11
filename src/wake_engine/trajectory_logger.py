"""Wake-phase trajectory logger: captures user corrections, conflict facts, and verifiable QA."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryRecord


@dataclass
class ParsedMemoryUnit:
    entity_key: str
    content: str
    fact_value: str
    conflict_group: str
    metadata: dict[str, Any]


class TrajectoryLogger:
    """Extracts structured episodic memories from wake interactions and MAB chunks."""

    _SERIAL_HOSTED_RE = re.compile(
        r"^\s*(\d+)\.\s*(.+?)\s+is\s+hosted\s+in\s+(.+?)\.?\s*$", re.IGNORECASE
    )
    # General English Subject-Predicate-Object grammar for numbered declarative facts
    # (captures `<aux/verb> ... <preposition>` predicates so distinct predicates on the
    # same subject never collide and `fact_value` isolates the clean target entity).
    _SERIAL_PREDICATE_RE = re.compile(
        r"^\s*(\d+)\.\s*(.+?)\s+"
        r"((?:is|was|are|were)\s+(?:[a-z]+\s+){1,4}?(?:to|of|in|for|by|with|at)(?:\s+the\s+[a-z]+\s+of)?|"
        r"(?:died|worked|works|plays|speaks|has|originated|belongs|lives|holds)\s+"
        r"(?:[a-z]+\s+){0,3}?(?:to|of|in|for|by|with|at)(?:\s+the\s+[a-z]+\s+of)?|"
        r"(?:plays|speaks|has)\s+the\s+[a-z]+\s+of)\s+(.+?)\.?\s*$",
        re.IGNORECASE,
    )
    _SERIAL_IS_RE = re.compile(
        r"^\s*(\d+)\.\s*(.+)\s+is\s+(.+?)\.?\s*$", re.IGNORECASE
    )
    _PLAIN_IS_RE = re.compile(
        r"^(?:(?:actually|update|correction|note)\s*[:,]\s*)?(.+?)\s+is\s+(?:now\s+)?(.+?)\.?\s*$",
        re.IGNORECASE,
    )
    _ICL_PAIR_RE = re.compile(
        r"^(?:Context:[ \t]*)?([^\r\n]+?)\r?\n[ \t]*label:[ \t]*(\d+)[ \t]*$", re.IGNORECASE | re.MULTILINE
    )
    # General multilingual free-text conflict / update patterns (EN + ZH + code-switched)
    _EN_NEGATION_SWITCH_RE = re.compile(
        r"(?:^|[—:\-]\s*)([A-Za-z0-9][\w\s\-]{1,40}?)\s+is\s+no\s+longer\s+"
        r"(?:using|keeping|on|set\s+to)\s+.+?\s+for\s+([\w\s\-]{2,40}?)\s*[;,]\s*"
        r"(?:we\s+)?(?:switched|changed|moved|updated|set)\s+(?:it|that|this)?\s*to\s+"
        r"(.+?)(?:\s+(?:today|now|recently|permanently))?\.?\s*$",
        re.IGNORECASE,
    )
    _EN_SETUP_EQ_RE = re.compile(
        r"(?:set\s+up|configured|initialized|created)\s+([A-Za-z0-9][\w\s\-]{1,40}?)\s+"
        r"with\s+([\w\s\-]{2,40}?)\s*(?:=|to|as)\s*(.+?)\.?\s*$",
        re.IGNORECASE,
    )
    _EN_UPDATE_TO_RE = re.compile(
        r"(?:^|[:\-—]\s*)(?:(?:quick\s+)?update(?:\s+on\s+(?:it|that|this))?\s*[:\-—]\s*)?"
        r"([A-Za-z0-9][\w\s\-]{1,40}?)\s+(?:moved|changed|updated|switched|set)\s+"
        r"(?:its|their|the)?\s*([\w\s\-]{2,40}?)\s+to\s+(.+?)"
        r"(?:\s+(?:last\s+\w+|today|now|yesterday|recently))?\.?\s*$",
        re.IGNORECASE,
    )
    _ZH_NEGATION_SWITCH_RE = re.compile(
        r"(?:^|[：:—\-]\s*)([^，。；：:\-—]{2,32}?)\s*不再使用.+?作为\s*"
        r"([^，。；：]{2,24}?)[，,；;].*?(?:切换为|改为|更新为|改成了|变更为)\s*"
        r"([^。；\n]+?)[。；\s]*$"
    )
    _ZH_POSSESSIVE_UPDATE_RE = re.compile(
        r"(?:^|[：:—\-]\s*|(?:最初配置里|会议纪要|最新更正|补充一下)\s*[：:里]?\s*)"
        r"([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{1,32}?)\s*的\s*"
        r"([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{1,24}?)\s*"
        r"(?:最初定为|写的是|已统一更新为|已正式切换为|已更新为|已切换为|已改为|改为|改成了|更新为|切换为|设为|定为)\s*"
        r"([^。；\n]+?)[。；\s]*$"
    )
    _ZH_ANAPHORA_BA_RE = re.compile(
        r"(?:刚才提到的)?(该服务|该系统|该项目|它|这个服务|此服务)\s*把\s*"
        r"([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{1,24}?)\s*"
        r"(?:临时|正式|统一)?(?:改成了|改为|更新为|切换为|设为)\s*"
        r"([^。；\n]+?)[。；\s]*$"
    )
    _ANAPHORA_SUBJECTS = frozenset(
        {
            "it",
            "that service",
            "this service",
            "the service",
            "that system",
            "this system",
            "该服务",
            "该系统",
            "该项目",
            "它",
            "这个服务",
            "此服务",
        }
    )

    def __init__(self, db: EpisodicMemoryDB) -> None:
        self.db = db
        self._last_subject: str = ""

    def _resolve_subject(self, raw_subject: str) -> str:
        """Resolve anaphoric references (e.g. 'that service', '该服务') to last active subject."""
        cleaned = re.sub(
            r"^(?:最初配置里|会议纪要|最新更正|补充一下|correction|update|note)\s*[:：—\-]?\s*",
            "",
            raw_subject.strip(),
            flags=re.IGNORECASE,
        ).strip()
        if cleaned.lower() in self._ANAPHORA_SUBJECTS and self._last_subject:
            return self._last_subject
        if cleaned and cleaned.lower() not in self._ANAPHORA_SUBJECTS:
            self._last_subject = cleaned
        return cleaned

    @staticmethod
    def normalize_entity_key(raw_key: str) -> str:
        cleaned = re.sub(r"[^\w\s\-]", " ", raw_key.lower())
        cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned.strip())
        return re.sub(r"\s+", " ", cleaned).strip()

    def parse_chunk(self, chunk: str) -> list[ParsedMemoryUnit]:
        """Parse a MemoryAgentBench chunk or multi-line note into normalized units."""
        units: list[ParsedMemoryUnit] = []

        # Case 1: Test-Time Learning (ICL Context -> label pairs)
        icl_matches = self._ICL_PAIR_RE.findall(chunk)
        if icl_matches:
            for ctx, lbl in icl_matches:
                ctx_clean = ctx.strip()
                lbl_clean = lbl.strip()
                ekey = f"icl:{self.normalize_entity_key(ctx_clean)}"
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=f"Context: {ctx_clean}\nlabel: {lbl_clean}",
                        fact_value=lbl_clean,
                        conflict_group=ekey,
                        metadata={"task_type": "ttl_icl"},
                    )
                )
            return units

        # Case 2: Conflict Resolution serial-numbered facts or general declarative rules
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue

            m_hosted = self._SERIAL_HOSTED_RE.match(line)
            if m_hosted:
                serial, subj, val = int(m_hosted.group(1)), m_hosted.group(2).strip(), m_hosted.group(3).strip().rstrip(".")
                ekey = self.normalize_entity_key(subj)
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=line,
                        fact_value=val,
                        conflict_group=ekey,
                        metadata={"serial": serial, "task_type": "conflict_resolution"},
                    )
                )
                continue

            m_pred = self._SERIAL_PREDICATE_RE.match(line)
            if m_pred:
                serial = int(m_pred.group(1))
                subj = m_pred.group(2).strip()
                pred = m_pred.group(3).strip()
                val = m_pred.group(4).strip().rstrip(".")
                ekey = self.normalize_entity_key(f"{subj} {pred}")
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=line,
                        fact_value=val,
                        conflict_group=ekey,
                        metadata={
                            "serial": serial,
                            "subject": subj,
                            "predicate": pred.lower(),
                            "task_type": "conflict_resolution",
                        },
                    )
                )
                continue

            m_is = self._SERIAL_IS_RE.match(line)
            if m_is:
                serial, subj, val = int(m_is.group(1)), m_is.group(2).strip(), m_is.group(3).strip().rstrip(".")
                ekey = self.normalize_entity_key(subj)
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=line,
                        fact_value=val,
                        conflict_group=ekey,
                        metadata={"serial": serial, "task_type": "conflict_resolution"},
                    )
                )
                continue

            # Multilingual free-text conflict / update / negation patterns
            ft_match: tuple[str, str, str] | None = None
            for pat in (
                self._EN_NEGATION_SWITCH_RE,
                self._EN_SETUP_EQ_RE,
                self._EN_UPDATE_TO_RE,
                self._ZH_NEGATION_SWITCH_RE,
                self._ZH_POSSESSIVE_UPDATE_RE,
                self._ZH_ANAPHORA_BA_RE,
            ):
                m_ft = pat.search(line)
                if m_ft:
                    raw_subj, raw_attr, raw_val = (
                        m_ft.group(1).strip(),
                        m_ft.group(2).strip(),
                        m_ft.group(3).strip().rstrip(".。;；"),
                    )
                    ft_match = (self._resolve_subject(raw_subj), raw_attr, raw_val)
                    break

            if ft_match is not None:
                subj, attr, val = ft_match
                ekey = self.normalize_entity_key(f"{subj} {attr}")
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=f"{subj} {attr} = {val}",
                        fact_value=val,
                        conflict_group=ekey,
                        metadata={
                            "task_type": "free_text_conflict",
                            "subject": subj,
                            "attribute": attr,
                            "raw_text": line,
                        },
                    )
                )
                continue

            m_plain = self._PLAIN_IS_RE.match(line)
            if m_plain:
                subj, val = m_plain.group(1).strip(), m_plain.group(2).strip().rstrip(".")
                ekey = self.normalize_entity_key(subj)
                units.append(
                    ParsedMemoryUnit(
                        entity_key=ekey,
                        content=line,
                        fact_value=val,
                        conflict_group=ekey,
                        metadata={"task_type": "declarative_rule"},
                    )
                )
                continue

            # Fallback: store raw line with normalized key
            ekey = self.normalize_entity_key(line[:64]) or "misc"
            units.append(
                ParsedMemoryUnit(
                    entity_key=ekey,
                    content=line,
                    fact_value="",
                    conflict_group=ekey,
                    metadata={"task_type": "raw_note"},
                )
            )

        return units

    def ingest_chunk(
        self,
        chunk: str,
        source: str = "wake_chunk",
        consolidation_cycle: int = 0,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[MemoryRecord], list[str]]:
        """Parse a chunk and upsert all units into EpisodicMemoryDB with conflict override."""
        inserted: list[MemoryRecord] = []
        all_deprecated: list[str] = []
        for unit in self.parse_chunk(chunk):
            meta = {**unit.metadata, **(extra_metadata or {})}
            rec, dep_ids = self.db.upsert_memory(
                entity_key=unit.entity_key,
                conflict_group=unit.conflict_group,
                content=unit.content,
                fact_value=unit.fact_value,
                source=source,
                metadata=meta,
                consolidation_cycle=consolidation_cycle,
            )
            inserted.append(rec)
            all_deprecated.extend(dep_ids)
        return inserted, all_deprecated

    def record_correction(
        self,
        entity_key: str,
        new_content: str,
        fact_value: str = "",
        consolidation_cycle: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[MemoryRecord, list[str]]:
        """Explicitly log an online user correction, deprecating any prior rule."""
        norm_key = self.normalize_entity_key(entity_key)
        return self.db.upsert_memory(
            entity_key=norm_key,
            conflict_group=norm_key,
            content=new_content,
            fact_value=fact_value,
            source="user_correction",
            metadata=metadata or {"correction": True},
            consolidation_cycle=consolidation_cycle,
        )
