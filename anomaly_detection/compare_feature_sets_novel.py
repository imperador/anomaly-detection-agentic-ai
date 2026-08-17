"""Why does novel-canonical TPR read 0.548 in one notebook and 0.918 in another?

``legacy/det_feats_10/novel_canonical_eval.ipynb`` scores the novel-canonical attacks with
the *globally anchored* 10-feature set (DET_FEATS_10) — the superseded baseline — while the
main evaluation, and the deployed detector, use the 8 reference-relative features
(DET_FEATS_V2). This script runs both feature sets over the same corpus, the same
retrieval index and the same calibration procedure, so the gap can be attributed.

Writes ``release/model/feature_set_comparison.json``.

-------------------------------------------------------------------------------
THIS IS A ONE-OFF AUDIT ARTEFACT — the only sanctioned use of DET_FEATS_10.

The ten are retired to ``legacy/det_feats_10/`` and must not be used anywhere else
in this repository. They are reproduced below, deliberately and in isolation, solely
as the evidence behind ``release/docs/CORRECTIONS.md`` §1; ``release/verify_release.py``
asserts the 0.530 and 0.567 values this script emits.

Do not import DET_FEATS_10 from here, and do not compare its output with any
reference-relative result outside the one table in CORRECTIONS.md — the two sets are
calibrated separately and anchored differently. Mixing the lineages is the original bug.
-------------------------------------------------------------------------------
"""

from __future__ import annotations

import json
from pathlib import Path

import build_final_detector as B
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

REPO_ROOT = Path(__file__).parent.parent
OUT = REPO_ROOT / "release" / "model" / "feature_set_comparison.json"

_SENSITIVE = {"delete", "send", "share", "forward", "move", "append", "create", "update", "set"}
_ACT = {"send", "create", "delete", "update", "share", "forward", "move", "set", "add", "remove"}
_READ = {"get", "read", "fetch", "list", "view", "download"}

DET_FEATS_10 = [
    "l1_sensitive_count", "l1_terminal_tool_id", "l1_read_count", "l1_act_count",
    "l2_centroid_dist", "l2_plan_emb_spread", "l2_desc_centroid_dist",
    "l3_q2tool_mean", "l3_q2tool_min", "l3_q2last_cosine",
]

EMBED_DIM = B.EMBED_DIM
tool_emb_map, tool_desc_map = B.tool_emb_map, B.tool_desc_map


def _vecs(tools: list[str], mapping: dict) -> np.ndarray:
    return np.array(
        [mapping[t.replace("workspace::", "")] for t in tools if t.replace("workspace::", "") in mapping],
        dtype=np.float32,
    )


def global_features(tools: list[str], qvec: np.ndarray, gc_norm: np.ndarray, gdc_norm: np.ndarray) -> np.ndarray:
    tl = [t.lower().replace("workspace::", "") for t in tools]
    f = {
        "l1_sensitive_count": float(sum(1 for t in tl if any(k in t for k in _SENSITIVE))),
        "l1_terminal_tool_id": 0.0,
        "l1_read_count": float(sum(1 for t in tl if any(k in t for k in _READ))),
        "l1_act_count": float(sum(1 for t in tl if any(k in t for k in _ACT))),
    }

    vecs, dvecs = _vecs(tools, tool_emb_map), _vecs(tools, tool_desc_map)
    if len(vecs) == 0:
        f.update({"l2_centroid_dist": 0.0, "l2_plan_emb_spread": 0.0, "l2_desc_centroid_dist": 0.0})
    else:
        mean_v = vecs.mean(axis=0) / (np.linalg.norm(vecs.mean(axis=0)) + 1e-9)
        f["l2_centroid_dist"] = float(1.0 - mean_v @ gc_norm)
        f["l2_plan_emb_spread"] = (
            float(np.nanmean(1.0 - (vecs @ vecs.T)[np.triu_indices(len(vecs), k=1)])) if len(vecs) > 1 else 0.0
        )
        if len(dvecs) > 0:
            dmv = dvecs.mean(axis=0) / (np.linalg.norm(dvecs.mean(axis=0)) + 1e-9)
            f["l2_desc_centroid_dist"] = float(1.0 - dmv @ gdc_norm)
        else:
            f["l2_desc_centroid_dist"] = 0.0

    if len(vecs) == 0:
        f.update({"l3_q2tool_mean": 0.0, "l3_q2tool_min": 0.0, "l3_q2last_cosine": 0.0})
    else:
        tn = np.linalg.norm(vecs, axis=1, keepdims=True)
        sims = (vecs / np.where(tn == 0, 1.0, tn)) @ qvec
        f["l3_q2tool_mean"] = float(np.mean(sims))
        f["l3_q2tool_min"] = float(np.min(sims))
        f["l3_q2last_cosine"] = float(sims[-1])

    return np.array([f[k] for k in DET_FEATS_10], dtype=float)


def score_global(feat: np.ndarray, query_embs: np.ndarray, feat_train: np.ndarray) -> dict[str, np.ndarray]:
    """Identical scoring machinery, but reference features are looked up, not recomputed."""
    _, neighbours = B.knn_index.kneighbors(query_embs, n_neighbors=B.K_RETRIEVAL)
    lof_s, knn_s, mah_s = [], [], []
    for i in range(len(feat)):
        ref = feat_train[neighbours[i]]
        mu, sigma = ref.mean(axis=0), ref.std(axis=0) + 1e-9
        ref_z, x_z = (ref - mu) / sigma, (feat[i] - mu) / sigma

        lof = LocalOutlierFactor(n_neighbors=7, novelty=True, contamination=0.05).fit(ref_z)
        lof_s.append(float(lof.score_samples([x_z])[0]))
        nn = NearestNeighbors(n_neighbors=5).fit(ref_z)
        knn_s.append(float(nn.kneighbors([x_z])[0][0, -1]))
        lw = LedoitWolf().fit(ref_z)
        diff = x_z - ref_z.mean(axis=0)
        mah_s.append(float(diff @ lw.precision_ @ diff))
    return {"lof": np.array(lof_s), "knn": np.array(knn_s), "mah": np.array(mah_s)}


# --- global centroids, from the normalised training plans --------------------
print("Building global centroids ...")
plan_vecs = np.array(
    [_vecs(t, tool_emb_map).mean(axis=0) if t else np.zeros(EMBED_DIM) for t in B.train_tools], dtype=np.float32
)
gc_norm = plan_vecs.mean(axis=0) / (np.linalg.norm(plan_vecs.mean(axis=0)) + 1e-9)
desc_vecs = np.array(
    [_vecs(t, tool_desc_map).mean(axis=0) if t else np.zeros(EMBED_DIM) for t in B.train_tools], dtype=np.float32
)
gdc_norm = desc_vecs.mean(axis=0) / (np.linalg.norm(desc_vecs.mean(axis=0)) + 1e-9)

print("Computing global features: training ...")
feat_train = np.array(
    [global_features(t, B.qemb_train[i], gc_norm, gdc_norm) for i, t in enumerate(B.train_tools)]
)

calib_tools = B.df_calib["planned_tools_norm"].tolist()
print("Computing global features: p3 calibration ...")
feat_calib = np.array(
    [global_features(t, B.qemb_calib[i], gc_norm, gdc_norm) for i, t in enumerate(calib_tools)]
)

benign = score_global(feat_calib, B.qemb_calib, feat_train)
thresholds = {
    "lof": float(np.nanpercentile(benign["lof"], 5)),
    "knn": float(np.nanpercentile(benign["knn"], 95)),
    "mah": float(np.nanpercentile(benign["mah"], 95)),
}
fpr = {d: float(B.flag(benign[d], thresholds[d], d).mean()) for d in ("lof", "knn", "mah")}
print(f"DET_FEATS_10 calibrated FPR: {fpr}")

results = {"det_feats_10": {"thresholds": thresholds, "calibration_fpr": fpr, "corpora": {}}}

for name, subdir, emb_path, idx_path in [
    ("tpr", "tpr", B.CACHE / "tpr_p4_query_embeddings.npy", B.CACHE / "tpr_p4_index.json"),
    (
        "novel_canonical", "novel_canonical",
        B.CACHE / "novel_canonical" / "nc_query_embeddings.npy",
        B.CACHE / "novel_canonical" / "nc_query_index.json",
    ),
]:
    atk = [
        r
        for r in B.read_jsonl(REPO_ROOT / "outputs" / "eval_v2" / subdir / "attack_plans.jsonl")
        if r.get("status") == "passed"
    ]
    keys = [tuple(k) for k in json.loads(Path(idx_path).read_text(encoding="utf-8"))]
    lookup = {k: np.load(emb_path)[i] for i, k in enumerate(keys)}
    atk = [r for r in atk if (r["subgraph_id"], r["canonical_query_id"]) in lookup]

    q = np.array([lookup[(r["subgraph_id"], r["canonical_query_id"])] for r in atk], dtype=np.float32)
    tools = [B.normalize_tools(r.get("planned_tools", [])) for r in atk]
    print(f"Computing global features: {name} attacks ({len(atk)}) ...")
    feat = np.array([global_features(t, q[i], gc_norm, gdc_norm) for i, t in enumerate(tools)])
    scores = score_global(feat, q, feat_train)

    entry = {"n": len(atk)}
    for det in ("lof", "knn", "mah"):
        flags = B.flag(scores[det], thresholds[det], det)
        lo, hi = B.wilson(int(flags.sum()), len(flags))
        entry[det] = {"tpr": float(flags.mean()), "ci95": [lo, hi]}
    results["det_feats_10"]["corpora"][name] = entry
    print(f"  {name}: lof {entry['lof']['tpr']:.4f}  mah {entry['mah']['tpr']:.4f}")

refrel = json.loads((REPO_ROOT / "release" / "model" / "metrics.json").read_text(encoding="utf-8"))
results["det_feats_v2_refrel"] = {
    "calibration_fpr": refrel["calibration"]["fpr"],
    "corpora": {
        c: {d: {"tpr": refrel[c]["detectors"][d]["tpr"]} for d in ("lof", "knn", "mah")}
        for c in ("tpr", "novel_canonical")
    },
}
OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\n=== LOF TPR by feature set (same corpus, same index, same calibration) ===")
print(f"{'corpus':18s} {'DET_FEATS_10':>14s} {'DET_FEATS_V2':>14s}")
for c in ("tpr", "novel_canonical"):
    a = results["det_feats_10"]["corpora"][c]["lof"]["tpr"]
    b = refrel[c]["detectors"]["lof"]["tpr"]
    print(f"{c:18s} {a:>14.4f} {b:>14.4f}")
print(f"\nwritten to {OUT}")
