"""Tier B — harvest committed notebook outputs as read-only evidence.

The embedding cache (`anomaly_detection/cache/v2/*.npy`) is gitignored and absent, and
cannot be rebuilt without a GPU. Every notebook in this repo loads it in its setup
cells, so **no notebook can be executed**. Their already-committed outputs are
therefore the only evidence available for embedding-dependent tables.

This script only parses `.ipynb` JSON — it never executes anything. Notebooks with no
saved outputs are recorded with `has_outputs: false` so the audit can mark the claims
they back as UNVERIFIABLE rather than silently skipping them.

`legacy/` is scanned as well as `anomaly_detection/`: the only executed copy of the
clustering evaluation lives at `legacy/v2_clustering_evaluation_executed.ipynb`.

Run:
    .venv/bin/python verification/extract_notebook_evidence.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = HERE / "notebook_evidence.json"

SEARCH_DIRS = [REPO / "anomaly_detection", REPO / "legacy", REPO / "notebooks"]


def cell_text(cell: dict) -> list[str]:
    """All printed text from one cell, in order (streams and rich outputs alike)."""
    chunks = []
    for out in cell.get("outputs", []):
        if "text" in out:
            chunks.append("".join(out["text"]))
        data = out.get("data") or {}
        if "text/plain" in data:
            chunks.append("".join(data["text/plain"]))
    return [c for c in chunks if c.strip()]


def scan(path: Path) -> dict:
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    executed = [c for c in code_cells if c.get("outputs")]
    cells = {}
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        texts = cell_text(cell)
        if texts:
            cells[str(i)] = {"source_head": "".join(cell.get("source", []))[:200], "output": texts}
    return {
        "code_cells": len(code_cells),
        "cells_with_outputs": len(executed),
        "has_outputs": bool(executed),
        "outputs": cells,
    }


def main() -> None:
    evidence = {}
    for d in SEARCH_DIRS:
        if not d.exists():
            continue
        for nb_path in sorted(d.rglob("*.ipynb")):
            if ".ipynb_checkpoints" in nb_path.parts:
                continue
            evidence[str(nb_path.relative_to(REPO))] = scan(nb_path)

    OUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")

    unexecuted = [k for k, v in evidence.items() if not v.get("has_outputs") and "error" not in v]
    print(f"Scanned {len(evidence)} notebooks -> {OUT.relative_to(REPO)}")
    print(f"  executed:   {sum(1 for v in evidence.values() if v.get('has_outputs'))}")
    print(f"  NO outputs: {len(unexecuted)}")
    for k in unexecuted:
        print(f"    - {k}")


if __name__ == "__main__":
    main()
