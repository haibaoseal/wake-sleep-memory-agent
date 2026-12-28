"""Deterministic lookup for explicitly typed tables, outside the inference engine."""

from collections.abc import Iterable


def integer_record(
    rows: Iterable[str], key: str, width: int, *, separator: str = "|", max_rows: int = 4096
) -> tuple[int, ...]:
    """Resolve one unambiguous key in a bounded, unsigned integer table.

    Callers supply the table and key explicitly. Do not guess user intent or
    column meanings. Reject trailing garbage, duplicate identifiers, truncated
    records, unsupported number formats and unknown keys. No fuzzy matching.
    """
    if (
        not key
        or key.strip() != key
        or not 1 <= width <= 64
        or len(separator) != 1
        or not 1 <= max_rows <= 65536
    ):
        raise ValueError("Invalid lookup contract")
    seen: set[str] = set()
    chosen = None
    for i, line in enumerate(rows, 1):
        if i > max_rows or len(line) > 4096:
            raise ValueError("Input limit exceeded")
        cells = [s.strip(" \t") for s in line.split(separator)]
        if len(cells) != width + 1 or not cells[0] or not cells[0].isprintable() or cells[0] in seen:
            raise ValueError("Invalid or duplicate row")
        seen.add(cells[0])
        if any(not (v.isascii() and v.isdecimal() and len(v) <= 18) for v in cells[1:]):
            raise ValueError("Invalid unsigned integer")
        if cells[0] == key:
            chosen = tuple(map(int, cells[1:]))
    if chosen is None:
        raise ValueError("No matching record")
    return chosen
