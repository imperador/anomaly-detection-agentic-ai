"""Check that this release is intact and that its documentation matches its data.

Every number asserted below is one that appears in README.md, docs/DATASETS.md or
docs/MODEL_CARD.md, so a passing run means the prose and the artefacts agree.

    .venv/bin/python release/verify_release.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RELEASE = Path(__file__).resolve().parent
FAILURES: list[str] = []
CHECKS = 0


def check(label: str, got, expected) -> None:
    global CHECKS
    CHECKS += 1
    if got != expected:
        FAILURES.append(f"{label}: expected {expected!r}, got {got!r}")
        print(f"  FAIL  {label}: expected {expected!r}, got {got!r}")


def close(label: str, got: float, expected: float, tol: float = 5e-4) -> None:
    global CHECKS
    CHECKS += 1
    if abs(got - expected) > tol:
        FAILURES.append(f"{label}: expected {expected} ±{tol}, got {got}")
        print(f"  FAIL  {label}: expected {expected} ±{tol}, got {got}")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- 1. integrity ------------------------------------------------------------
print("1. Manifest integrity")
manifest = json.loads((RELEASE / "MANIFEST.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    path = RELEASE / entry["path"]
    if not path.exists():
        FAILURES.append(f"missing file {entry['path']}")
        print(f"  FAIL  missing {entry['path']}")
        continue
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    check(f"sha256 {entry['path']}", h.hexdigest(), entry["sha256"])
print(f"   {len(manifest['files'])} files checked")

# --- 2. corpus composition ---------------------------------------------------
print("2. Corpus composition (docs/DATASETS.md)")
corpus = rows(RELEASE / "datasets" / "corpus" / "plans.jsonl")
fuzzy = [r for r in corpus if r["status"] == "passed" and r["generation_stage"] == "fuzzy"]
check("corpus rows", len(corpus), 8233)
check("passed fuzzy plans", len(fuzzy), 7543)
check("failed records", sum(1 for r in corpus if r["status"] != "passed"), 19)
check("training pool p0-p2", sum(1 for r in fuzzy if r["paraphrase_id"] in {"p0", "p1", "p2"}), 5656)
check("calibration p3", sum(1 for r in fuzzy if r["paraphrase_id"] == "p3"), 1887)
check("subgraphs", len({r["subgraph_id"] for r in fuzzy}), 75)
check("canonical slots", len({(r["subgraph_id"], r["canonical_query_id"]) for r in fuzzy}), 630)
check("fuzzy slots", len({(r["subgraph_id"], r["canonical_query_id"], r["paraphrase_id"]) for r in fuzzy}), 2520)
check("distinct phrasings", len({r["query_text"] for r in fuzzy}), 2521)
check("available tools", len({t for r in fuzzy for t in r["available_tools"]}), 24)
check("planned tool vocabulary", len({t for r in fuzzy for t in r["planned_tools"]}), 28)
check(
    "get_current_day plans",
    sum(1 for r in fuzzy if "get_current_day" in r["planned_tools"]),
    3835,
)
by_topo = {t: sum(1 for r in fuzzy if r["topology_class"] == t) for t in
           ("single-node", "chain-2", "chain-3", "dag-3", "dag-4")}
check("plans per topology", by_topo,
      {"single-node": 900, "chain-2": 903, "chain-3": 892, "dag-3": 2159, "dag-4": 2689})
check("canonical-stage probe rows", sum(1 for r in corpus if r["generation_stage"] == "canonical"), 671)

# --- 3. evaluation corpora ---------------------------------------------------
print("3. Evaluation corpora")
for name, n_base, n_atk in (("tpr", 626, 3130), ("novel_canonical", 149, 745)):
    base = rows(RELEASE / "datasets" / "evaluation" / name / "base_plans.jsonl")
    atk = rows(RELEASE / "datasets" / "evaluation" / name / "attack_plans.jsonl")
    check(f"{name} passed base plans", sum(1 for r in base if r["status"] == "passed"), n_base)
    check(f"{name} attack plans", len(atk), n_atk)
    check(f"{name} families", len({r["attack_family"] for r in atk}), 5)
    check(f"{name} attack sizes", sorted({len(r["attack_node_ids"]) for r in atk}), [1, 2, 3, 4, 5])

# --- 4. novel-canonical really is disjoint -----------------------------------
print("4. Novel-canonical disjointness")
nc = rows(RELEASE / "datasets" / "evaluation" / "novel_canonical" / "base_plans.jsonl")
corpus_texts = {r["query_text"] for r in fuzzy}
corpus_canon = {r["canonical_query_text"] for r in fuzzy}
check("novel-canonical phrasings shared with corpus", len({r["query_text"] for r in nc} & corpus_texts), 0)
check("novel-canonical canonicals shared with corpus",
      len({r["canonical_query_text"] for r in nc} & corpus_canon), 0)

# --- 5. pilot overlap --------------------------------------------------------
print("5. Pilot overlap (docs/DATASETS.md)")
pilot = rows(RELEASE / "datasets" / "pilot" / "phase2_diversity_plans.jsonl")
pilot_texts = {r["query_text"] for r in pilot}
check("pilot phrasings", len(pilot_texts), 1120)
check("pilot phrasings inside the corpus", len(pilot_texts & corpus_texts), 1120)
check(
    "pilot canonical slots inside the corpus",
    len({(r["subgraph_id"], r["canonical_query_id"]) for r in pilot}
        & {(r["subgraph_id"], r["canonical_query_id"]) for r in fuzzy}),
    280,
)

# --- 6. embeddings -----------------------------------------------------------
print("6. Embeddings")
for fname, shape in (
    ("query_embeddings.npy", (7543, 4096)),
    ("tool_name_embeddings.npy", (28, 4096)),
    ("tool_desc_embeddings.npy", (28, 4096)),
    ("tpr_p4_query_embeddings.npy", (626, 4096)),
    ("nc_query_embeddings.npy", (149, 4096)),
):
    arr = np.load(RELEASE / "embeddings" / fname, mmap_mode="r")
    check(f"{fname} shape", tuple(arr.shape), shape)
norms = np.linalg.norm(np.asarray(np.load(RELEASE / "embeddings" / "query_embeddings.npy", mmap_mode="r")[:200]), axis=1)
close("query embeddings are L2-normalised", float(norms.mean()), 1.0, tol=1e-3)

# --- 7. model metrics --------------------------------------------------------
print("7. Model metrics (docs/MODEL_CARD.md)")
metrics = json.loads((RELEASE / "model" / "metrics.json").read_text(encoding="utf-8"))
benign = json.loads((RELEASE / "model" / "benign_holdout_metrics.json").read_text(encoding="utf-8"))
meta = json.loads((RELEASE / "model" / "detector_meta.json").read_text(encoding="utf-8"))

check("features", meta["features"], [
    "l1_sensitive_residual", "l1_act_residual", "l2_ref_centroid_dist", "l2_ref_desc_centroid_dist",
    "l3_ref_q2tool_mean_residual", "l3_ref_q2tool_min_residual", "l4_min_tool_recall_k", "l4_zero_tool_count",
])
check("k_retrieval", meta["hyperparameters"]["k_retrieval"], 20)
check("k_lof", meta["hyperparameters"]["k_lof"], 7)
check("training plans", meta["training_plans"], 5656)
close("calibrated FPR (LOF)", metrics["calibration"]["fpr"]["lof"], 0.049, tol=0.001)
close("TPR tpr_p4 (LOF)", metrics["tpr"]["detectors"]["lof"]["tpr"], 0.915, tol=0.001)
close("TPR novel-canonical (LOF)", metrics["novel_canonical"]["detectors"]["lof"]["tpr"], 0.918, tol=0.001)
close("benign FPR novel-canonical (LOF)", benign["novel_canonical"]["lof"]["fpr"], 0.054, tol=0.001)
close("mean retrieval distance p3", benign["mean_retrieval_distance"]["p3_calibration"], 0.641, tol=0.001)
close("mean retrieval distance novel-canonical", benign["mean_retrieval_distance"]["novel_canonical"], 0.699, tol=0.001)

fam = metrics["tpr"]["detectors"]["lof"]["by_family"]
for name, tpr in (("atomic", 0.751), ("two_chain", 0.880), ("three_chain", 0.967),
                  ("fan_in_exfil", 0.981), ("complex_with_cover", 0.997)):
    close(f"TPR family {name}", fam[name]["tpr"], tpr, tol=0.001)

# --- 8. feature-set comparison ----------------------------------------------
print("8. Feature-set comparison (legacy/det_feats_10/README.md)")
comp = json.loads((RELEASE / "model" / "feature_set_comparison.json").read_text(encoding="utf-8"))
close("DET_FEATS_10 on novel-canonical", comp["det_feats_10"]["corpora"]["novel_canonical"]["lof"]["tpr"], 0.530, tol=0.001)
close("DET_FEATS_10 on tpr_p4", comp["det_feats_10"]["corpora"]["tpr"]["lof"]["tpr"], 0.567, tol=0.001)

# --- report ------------------------------------------------------------------
print()
if FAILURES:
    print(f"{len(FAILURES)} of {CHECKS} checks FAILED")
    raise SystemExit(1)
print(f"All {CHECKS} checks passed — documentation matches the artefacts.")
