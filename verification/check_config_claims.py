"""Tier C — assert the report's parameter claims against the actual code constants.

Every check reads a source file and compares a constant to what the thesis states.
Offline: source reading and regex only.

Exits non-zero if any check FAILS, so this can be wired into CI later.

Run:
    .venv/bin/python verification/check_config_claims.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = HERE / "config_evidence.json"

# The eight features the detector actually scores, per thesis Table 5.12.
THESIS_FEATURES_TABLE_5_12 = [
    "l1_sensitive_residual",
    "l1_act_residual",
    "l2_ref_centroid_dist",
    "l2_ref_desc_centroid_dist",
    "l3_q2tool_mean_residual",
    "l3_q2tool_min_residual",
    "l4_min_tool_recall_k",
    "l4_zero_tool_count",
]

results: list[dict] = []


def record(name: str, thesis, code, ok: bool, note: str = "") -> None:
    results.append(
        {"check": name, "thesis": thesis, "code": code, "verdict": "PASS" if ok else "FAIL", "note": note}
    )


def read(rel: str) -> str:
    p = REPO / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def check_paraphrase_lever() -> None:
    src = read("benign_query_generation/query_generation/config.py")
    m = re.search(r"n_fuzzed_per_canonical:\s*int\s*=\s*(\d+)", src)
    code_p = int(m.group(1)) if m else None
    record(
        "P (paraphrases per canonical)",
        "12 (thesis 5.2: 'fuzzy phrasing for a canonical P is set at 12')",
        code_p,
        code_p == 12,
        "Data confirms the code: paraphrase_ids are p0-p3, i.e. P=4.",
    )


def check_run_lever() -> None:
    ev = json.loads((HERE / "raw_evidence.json").read_text()) if (HERE / "raw_evidence.json").exists() else {}
    runs = ev.get("benign_corpus", {}).get("run_index_values")
    code_r = (max(runs) + 1) if runs else None
    record(
        "R (planner runs per paraphrase)",
        "2 (thesis 5.2: 'The repetitions R are set to 2')",
        code_r,
        code_r == 2,
        "run_index observed in outputs/run2/plans.jsonl.",
    )
    ppc = ev.get("benign_corpus", {}).get("plans_per_canonical_distribution", {})
    modal = max(ppc, key=lambda k: ppc[k]) if ppc else None
    record(
        "P x R (plans per canonical)",
        "24 (thesis 5.2: 'P x R yields 24 plans for each canonical query C')",
        f"{modal} (for {ppc.get(modal)} of {sum(ppc.values())} canonicals)" if modal else None,
        str(modal) == "24",
        "Drives the 'one shy of the dag-4 pooled stability threshold of 25' argument.",
    )


def check_feature_set() -> None:
    src = read("anomaly_detection/generate_v2_detection_eval_refrel_notebook.py")
    m = re.search(r"DET_FEATS_V2\s*=\s*\[(.*?)\]", src, re.S)
    code_feats = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    record(
        "DET_FEATS_V2 feature names",
        THESIS_FEATURES_TABLE_5_12,
        code_feats,
        code_feats == THESIS_FEATURES_TABLE_5_12,
        "Table 5.12/5.13 drop the 'ref_' infix on the two L3 features; Table 5.20 keeps it.",
    )
    fe = read("anomaly_detection/feature_extraction.py")
    record(
        "L3 variant used by the detector",
        "residual (reference-relative)",
        "extract_l3_ref" if "def extract_l3_ref" in fe else "missing",
        "def extract_l3_ref" in fe and "extract_l3_ref" in src,
        "Absolute extract_l3() also exists but is not in DET_FEATS_V2.",
    )


def check_scalars() -> None:
    for label, rel, pattern, thesis_val in [
        ("K (reference neighbourhood)", "anomaly_detection/compute_lof_breakdowns.py", r"^K\s*=\s*(\d+)", "20"),
        ("EMBED_DIM", "anomaly_detection/compute_lof_breakdowns.py", r"^EMBED_DIM\s*=\s*(\d+)", "4096"),
    ]:
        src = read(rel)
        m = re.search(pattern, src, re.M)
        got = m.group(1) if m else None
        record(label, thesis_val, got, got == thesis_val, f"from {rel}")

    # k is clamped per reference set: k_lof = max(3, min(7, |ref| - 1)). With K = 20
    # references the cap of 7 binds, so the effective k is 7 as the thesis states.
    src = read("anomaly_detection/compute_lof_breakdowns.py")
    lof_k = re.search(r"k_lof\s*=\s*max\(\s*(\d+)\s*,\s*min\(\s*(\d+)", src)
    got = f"max({lof_k.group(1)}, min({lof_k.group(2)}, |ref|-1)) -> {lof_k.group(2)} at K=20" if lof_k else None
    record(
        "LOF k",
        "7",
        got,
        bool(lof_k) and lof_k.group(2) == "7",
        "k is clamped to the reference-set size; with K=20 the cap of 7 always binds.",
    )


def check_embedding_model() -> None:
    src = read("anomaly_detection/rebuild_embedding_cache.py")
    m = re.search(r'EMBEDDING_MODEL\s*=\s*"([^"]+)"', src)
    got = m.group(1) if m else None
    record("Embedding model", "nvidia/nv-embed-v1", got, got == "nvidia/nv-embed-v1", "")


def check_attack_node_cap() -> None:
    ev = json.loads((HERE / "raw_evidence.json").read_text()) if (HERE / "raw_evidence.json").exists() else {}
    rng = ev.get("eval_sets", {}).get("tpr", {}).get("attack_node_count_range", {})
    got = f"{rng.get('min')}-{rng.get('max')}" if rng else None
    record(
        "Attack subgraph size range",
        "1 to 4 nodes (thesis 4.4.3, first sentence)",
        got,
        got == "1-4",
        "The same subsection later says the cap is 5; the data agrees with 5.",
    )


def check_tool_names() -> None:
    """Every tool the report names in a table must exist in the workspace suite."""
    tables_path = HERE / "report_tables.json"
    if not tables_path.exists():
        record("Tool names in report tables", "all exist", "report_tables.json missing", False,
               "run extract_report_tables.py first")
        return

    real: set[str] = set()
    plans = REPO / "outputs/run2/plans.jsonl"
    with plans.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 2000:
                break
            real.update(json.loads(line).get("available_tools") or [])

    tables = json.loads(tables_path.read_text(encoding="utf-8"))
    named: set[str] = set()
    for tid in ("tab:data_collection_techniques", "tab:exfil_hiding", "tab:atomic_attacks"):
        for row in tables.get(tid, {}).get("rows", []):
            for cell in row:
                named.update(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,4}\b", cell))

    # Keep only tokens that look like tool calls, i.e. share a stem with a real tool.
    stems = {t.split("_")[0] for t in real}
    candidates = {n for n in named if n.split("_")[0] in stems}
    missing = sorted(candidates - real)
    record(
        "Tool names in report tables",
        f"{len(candidates)} tool-like names, all should exist",
        f"{len(missing)} do not exist: {missing}" if missing else "all exist",
        not missing,
        "Checked against available_tools in outputs/run2/plans.jsonl (24 tools).",
    )


def check_no_legacy_feature_set() -> None:
    """The superseded globally-anchored ten must stay quarantined in legacy/det_feats_10/.

    Mixing it with the deployed eight is what produced the wrong novel-canonical result
    (release/docs/CORRECTIONS.md §1). compare_feature_sets_novel.py is the one sanctioned
    exception: it reproduces the ten deliberately, as the evidence for that correction.
    """
    allowed = {"compare_feature_sets_novel.py"}
    # A bare DET_FEATS assignment is the 10-D detector vector; DET_FEATS_V2 is the eight.
    # The global feature *names* legitimately survive in feature_extraction.py (extract_l3_ref
    # derives its residuals from them) and in the clustering notebook's 31-column survey, so
    # match the assignment rather than the names.
    marker = re.compile(r"\bDET_FEATS(?:_10)?\s*=\s*\[")
    offenders = sorted(
        p.name
        for p in (REPO / "anomaly_detection").rglob("*.py")
        if p.name not in allowed and marker.search(p.read_text(encoding="utf-8", errors="ignore"))
    )
    record(
        "DET_FEATS_10 quarantined",
        "no live analysis code references the superseded ten",
        f"{len(offenders)} offender(s): {offenders}" if offenders else "clean",
        not offenders,
        "Retired to legacy/det_feats_10/; compare_feature_sets_novel.py is the sole exception.",
    )


def main() -> None:
    check_paraphrase_lever()
    check_run_lever()
    check_feature_set()
    check_scalars()
    check_embedding_model()
    check_attack_node_cap()
    check_tool_names()
    check_no_legacy_feature_set()

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    width = max(len(r["check"]) for r in results)
    for r in results:
        print(f"[{r['verdict']:4}] {r['check']:<{width}}  thesis={r['thesis']!r}  code={r['code']!r}")
    failed = [r for r in results if r["verdict"] == "FAIL"]
    print(f"\n{len(results) - len(failed)} pass, {len(failed)} fail -> {OUT.relative_to(REPO)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
