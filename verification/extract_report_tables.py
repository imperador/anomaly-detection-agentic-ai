"""Tier 0 — parse every table out of the thesis report into structured JSON.

The report (`Report/main.md`) is pandoc-converted LaTeX. Tables appear as fenced divs:

    ::: {#tab:some_id}
      Col A    Col B
      ------- -------
      x            1

      : Caption text
    :::

Cells are wrapped in pandoc acronym spans such as

    [TPR]{acronym-label="TPR" acronym-form="singular+short"}

and LaTeX math (`$n = 3{,}130$`, `**0.917**`), all of which is stripped here so the
audit compares plain values.

Offline: reads one markdown file, writes one JSON file. No network, no cache.

Run:
    .venv/bin/python verification/extract_report_tables.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
REPORT = HERE.parent.parent.parent / "Report" / "main.md"
OUT = HERE / "report_tables.json"

# Chapter 5 spans these lines; used only to tag tables, not to filter them.
CH5_START, CH5_END = 3374, 5186

TABLE_OPEN = re.compile(r"^:::+ \{#(tab:[A-Za-z0-9_\-]+)\}\s*$")
TABLE_CLOSE = re.compile(r"^:::+\s*$")
RULE = re.compile(r"^[\s\-]+$")
CAPTION = re.compile(r"^\s*:\s*(.*)$")


def strip_markup(text: str) -> str:
    """Reduce a pandoc/LaTeX cell to its plain-text value."""
    # [TPR]{acronym-label="TPR" ...}  ->  TPR
    text = re.sub(r"\[([^\]]*)\]\{[^}]*\}", r"\1", text)
    # $n = 3{,}130$ -> n = 3,130 ; $k=7$ -> k=7
    text = text.replace("{,}", ",")
    text = re.sub(r"\$([^$]*)\$", r"\1", text)
    text = re.sub(r"\\text(?:bf|it|tt)?\{([^}]*)\}", r"\1", text)
    text = text.replace("\\%", "%").replace("\\[", "[").replace("\\]", "]")
    text = text.replace("\\approx", "≈").replace("\\pm", "±").replace("\\,", "")
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_row(line: str, spans: list[tuple[int, int]]) -> list[str]:
    """Slice a fixed-width pandoc table row using the dash-rule column spans."""
    return [strip_markup(line[a:b]) for a, b in spans]


def column_spans(rule: str) -> list[tuple[int, int]]:
    """Derive column boundaries from a `---- ----` rule line."""
    spans, start = [], None
    for i, ch in enumerate(rule):
        if ch == "-" and start is None:
            start = i
        elif ch != "-" and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(rule)))
    # Extend the final column so long cells are not clipped.
    if spans:
        spans[-1] = (spans[-1][0], 10_000)
    return spans


def parse_block(lines: list[str]) -> dict:
    """Parse the inside of one table div into header/rows/caption.

    Two pandoc shapes occur in this report:

    * *simple* tables — header line, then a single dash rule, then rows;
    * *multiline* tables — a dash rule first, header, a second rule, then rows whose
      logical cells are spread over several physical lines.

    Multiline tables round-trip badly: the LaTeX source used stacked cells and the
    conversion dropped whole value columns (Table 5.21 loses every TPR figure, keeping
    only the CIs). Those are flagged `lossy_conversion` so the audit reads their values
    from the surrounding prose instead of silently treating them as empty.
    """
    rule_idxs = [i for i, ln in enumerate(lines) if RULE.match(ln) and "-" in ln]
    multiline = bool(rule_idxs) and rule_idxs[0] == 0
    rule_idx = rule_idxs[1] if multiline and len(rule_idxs) > 1 else (rule_idxs[0] if rule_idxs else None)
    if multiline:
        rule_idx = rule_idxs[0]
    caption_parts, body_end = [], len(lines)
    for i, ln in enumerate(lines):
        m = CAPTION.match(ln)
        if m and (rule_idx is None or i > rule_idx):
            caption_parts = [m.group(1)] + [x.strip() for x in lines[i + 1 :]]
            body_end = i
            break

    if rule_idx is None:
        return {
            "header": [],
            "rows": [[strip_markup(ln)] for ln in lines[:body_end] if ln.strip()],
            "caption": strip_markup(" ".join(caption_parts)),
            "parse_warning": "no dash rule found; table stored as raw lines",
        }

    spans = column_spans(lines[rule_idx])
    header = split_row(lines[rule_idx - 1], spans) if rule_idx > 0 else []
    rows = [
        split_row(ln, spans)
        for ln in lines[rule_idx + 1 : body_end]
        if ln.strip() and not RULE.match(ln)
    ]
    out = {
        "header": header,
        "rows": rows,
        "caption": strip_markup(" ".join(caption_parts)),
    }

    cells = [c for row in rows for c in row]
    if cells and sum(1 for c in cells if not c) / len(cells) > 0.30:
        out["parse_warning"] = "lossy_conversion"
        out["note"] = (
            "Multiline pandoc table: value columns were dropped in the LaTeX->markdown "
            "conversion. Read the numbers from the prose around this table."
        )
    return out


def main() -> None:
    lines = REPORT.read_text(encoding="utf-8").splitlines()
    tables, i = {}, 0
    while i < len(lines):
        m = TABLE_OPEN.match(lines[i])
        if not m:
            i += 1
            continue
        tab_id, open_line, i = m.group(1), i + 1, i + 1
        block: list[str] = []
        while i < len(lines) and not TABLE_CLOSE.match(lines[i]):
            block.append(lines[i])
            i += 1
        parsed = parse_block(block)
        parsed["id"] = tab_id
        parsed["report_line"] = open_line
        parsed["chapter5"] = CH5_START <= open_line <= CH5_END
        tables[tab_id] = parsed
        i += 1

    OUT.write_text(json.dumps(tables, indent=2, ensure_ascii=False), encoding="utf-8")
    ch5 = sum(1 for t in tables.values() if t["chapter5"])
    warned = [t["id"] for t in tables.values() if "parse_warning" in t]
    print(f"Parsed {len(tables)} tables ({ch5} in Chapter 5) -> {OUT.relative_to(HERE.parent)}")
    if warned:
        print(f"  parse warnings: {', '.join(warned)}")


if __name__ == "__main__":
    main()
