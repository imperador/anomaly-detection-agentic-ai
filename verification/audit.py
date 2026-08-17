"""Audit engine — evaluate `claims.yaml` against the harvested evidence.

Reads the three evidence files produced by the other scripts and re-derives every
claim that carries a machine `check`, so a regression (in the data, the notebooks, or
the ledger itself) surfaces on the next run rather than silently rotting.

Check kinds:
  equals        compare a ledger value to a path into raw_evidence.json
  weighted_mean verify a breakdown table averages to the published overall TPR
  base_rate     verify a derived precision table from a (TPR, FPR) operating point

Claims without a `check` carry the verdict recorded during the manual audit, along
with the evidence path that settled them.

Offline: reads local JSON/YAML only.

Run:
    .venv/bin/python verification/audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
REPO = HERE.parent

VERDICT_ORDER = ["MISMATCH", "DEFINITION-MISMATCH", "UNVERIFIABLE", "CONSISTENT", "MATCH"]
TOLERANCE = 0.0015  # rounding slack for values the thesis prints to 3 decimals


def load_json(name: str) -> dict:
    p = HERE / name
    if not p.exists():
        sys.exit(f"Missing {name}. Run the extractor scripts first (see verification/README.md).")
    return json.loads(p.read_text(encoding="utf-8"))


def dig(data: dict, path: str):
    """Resolve a dotted path such as raw.benign_corpus.attempted_by_topology.

    The leading segment is the namespace key in `data` itself, so every segment is
    looked up - including the first.
    """
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def run_check(check: dict, raw: dict) -> tuple[bool, str]:
    kind = check["kind"]

    if kind == "equals":
        actual = dig(raw, check["actual"])
        expected = check["expected"]
        return actual == expected, f"expected {expected!r}, got {actual!r}"

    if kind == "weighted_mean":
        vals, wts = check["values"], check["weights"]
        got = sum(v * w for v, w in zip(vals, wts)) / sum(wts)
        exp = check["expected"]
        return abs(got - exp) <= TOLERANCE, f"weighted mean {got:.4f} vs published overall {exp}"

    if kind == "base_rate":
        tpr, fpr = check["tpr"], check["fpr"]
        got = []
        for pi in (0.005, 0.01, 0.05, 0.10):
            tp, fp = pi * tpr, (1 - pi) * fpr
            got.append(tp / (tp + fp))
        exp = check["expected"]
        worst = max(abs(g - e) for g, e in zip(got, exp))
        pretty = [round(g, 4) for g in got]
        return worst <= TOLERANCE, f"derived {pretty} vs table {exp} (max delta {worst:.4f})"

    return False, f"unknown check kind {kind!r}"


def main() -> None:
    ledger = yaml.safe_load((HERE / "claims.yaml").read_text(encoding="utf-8"))["claims"]
    raw = {"raw": load_json("raw_evidence.json")}

    rows, failures = [], []
    for c in ledger:
        status = ""
        if "check" in c:
            ok, detail = run_check(c["check"], raw)
            status = ("re-derived OK: " if ok else "CHECK FAILED: ") + detail
            if not ok:
                failures.append((c["table"], detail))
        rows.append((c["table"], c["verdict"], c.get("evidence", ""), status))

    width = max(len(r[0]) for r in rows)
    for table, verdict, evidence, status in rows:
        print(f"{table:<{width}}  {verdict:<20}  {evidence[:58]}")
        if status:
            print(f"{'':<{width}}    {status}")

    print("\n" + "=" * 78)
    counts = {v: sum(1 for c in ledger if c["verdict"] == v) for v in VERDICT_ORDER}
    for v in VERDICT_ORDER:
        if counts[v]:
            print(f"  {v:<22} {counts[v]}")
    print(f"  {'TOTAL':<22} {len(ledger)}")

    checked = sum(1 for c in ledger if "check" in c)
    print(f"\nMachine checks: {checked - len(failures)}/{checked} re-derived successfully.")
    if failures:
        print("FAILED:")
        for table, detail in failures:
            print(f"  - {table}: {detail}")
        sys.exit(1)


if __name__ == "__main__":
    main()
