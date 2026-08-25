"""Score the benign base plans of every evaluation corpus with the final detector.

The attack-side numbers in ``release/model/metrics.json`` are only interpretable next to
the benign flag rate on the same query distribution: a detector that flags everything on
novel queries would post a high TPR there for the wrong reason. This script measures the
false-positive rate on

  * the 149 passed novel-canonical base plans,
  * the 626 passed tpr_p4 base plans,

using the thresholds calibrated on p3, and reports mean retrieval distance per corpus so
that reference quality can be compared directly.

Writes ``release/model/benign_holdout_metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_final_detector as B  # reuses the loaded index, thresholds and scorer
import numpy as np

REPO_ROOT = Path(__file__).parent.parent
OUT = REPO_ROOT / "release" / "model" / "benign_holdout_metrics.json"

CORPORA = {
    "tpr_p4": ("tpr", B.CACHE / "tpr_p4_query_embeddings.npy", B.CACHE / "tpr_p4_index.json"),
    "novel_canonical": (
        "novel_canonical",
        B.CACHE / "novel_canonical" / "nc_query_embeddings.npy",
        B.CACHE / "novel_canonical" / "nc_query_index.json",
    ),
}

THRESHOLDS = B.load_thresholds()
CALIB_FPR = json.loads((REPO_ROOT / "release" / "model" / "metrics.json").read_text())["calibration"]["fpr"]

results: dict = {"thresholds": THRESHOLDS, "calibration_fpr_p3": CALIB_FPR}

# reference distance for the calibration set, as the in-distribution baseline
d_calib, _ = B.knn_index.kneighbors(B.qemb_calib, n_neighbors=B.K_RETRIEVAL)
results["mean_retrieval_distance"] = {"p3_calibration": float(d_calib.mean())}

for name, (subdir, emb_path, idx_path) in CORPORA.items():
    plans = B.read_jsonl(REPO_ROOT / "outputs" / "eval_v2" / subdir / "plans.jsonl")
    passed = [r for r in plans if r.get("status") == "passed"]
    keys = [tuple(k) for k in json.loads(Path(idx_path).read_text(encoding="utf-8"))]
    embs = np.load(emb_path)
    lookup = {k: embs[i] for i, k in enumerate(keys)}

    tools = [B.normalize_tools(r.get("planned_tools", [])) for r in passed]
    q = np.array([lookup[(r["subgraph_id"], r["canonical_query_id"])] for r in passed], dtype=np.float32)

    dist, _ = B.knn_index.kneighbors(q, n_neighbors=B.K_RETRIEVAL)
    results["mean_retrieval_distance"][name] = float(dist.mean())

    print(f"Scoring {name} benign base plans: {len(passed)}")
    scores = B.score_plans(tools, q, name)

    entry = {"n": len(passed)}
    for det in ("lof", "knn", "mah"):
        valid = ~np.isnan(scores[det])
        flags = B.flag(scores[det][valid], THRESHOLDS[det], det)
        lo, hi = B.wilson(int(flags.sum()), int(valid.sum()))
        entry[det] = {"fpr": float(flags.mean()), "ci95": [lo, hi], "n": int(valid.sum())}
    results[name] = entry

OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\n=== benign flag rates (false positives) ===")
print(f"{'corpus':18s} {'n':>5s}  {'LOF':>7s} {'M-LW':>7s} {'k-NN':>7s}  {'mean ret. dist':>14s}")
print(f"{'p3 (calibration)':18s} {CALIB_FPR['lof']:>12.4f} {CALIB_FPR['mah']:>7.4f} {CALIB_FPR['knn']:>7.4f}"
      f"  {results['mean_retrieval_distance']['p3_calibration']:>14.4f}")
for name in CORPORA:
    e = results[name]
    print(
        f"{name:18s} {e['n']:>5d}  {e['lof']['fpr']:>7.4f} {e['mah']['fpr']:>7.4f} {e['knn']['fpr']:>7.4f}"
        f"  {results['mean_retrieval_distance'][name]:>14.4f}"
    )
print(f"\nwritten to {OUT}")
