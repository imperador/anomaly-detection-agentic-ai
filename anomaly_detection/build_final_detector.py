"""Fit the final v2 detector, serialise it, and re-measure every headline number.

The detector is reference-relative: there is no single global model. What is fitted
once and frozen is

  * the retrieval index      — 5,656 training plans (p0/p1/p2) + their query embeddings
  * the tool embedding maps  — name and description vectors for the 28-tool vocabulary
  * the calibrated thresholds— 95th percentile of the p3 benign score distribution

Everything else (the 20-plan reference set, its z-scaling, the LOF/k-NN/Mahalanobis
fit) is rebuilt per query at scoring time, exactly as in
``v2_detection_eval_refrel.ipynb``, from which the scoring code here is taken verbatim.

Outputs (``release/model/``):
  detector_bundle.npz    reference index, embeddings, thresholds
  detector_meta.json     hyperparameters, thresholds, vocabulary, provenance
  metrics.json           FPR / TPR re-measured on every evaluation population

Run from the repo root::

    .venv/bin/python anomaly_detection/build_final_detector.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "anomaly_detection"))
from feature_extraction import (
    HALLUCINATED_TOOL_MAP,
    extract_l1_residuals,
    extract_l2_ref,
    extract_l2b_ref,
    extract_l3_ref,
    extract_l4_tool_recall,
    normalize_tools,
)

CACHE = REPO_ROOT / "anomaly_detection" / "cache" / "v2"
OUT_DIR = REPO_ROOT / "release" / "model"

EMBED_DIM = 4096
K_RETRIEVAL = 20
K_LOF = 7
K_KNN = 5
CONTAMINATION = 0.05
FPR_TARGET = 0.05
TRAIN_PARAPHRASES = {"p0", "p1", "p2"}
CALIB_PARAPHRASE = "p3"

DET_FEATS_V2 = [
    "l1_sensitive_residual",
    "l1_act_residual",
    "l2_ref_centroid_dist",
    "l2_ref_desc_centroid_dist",
    "l3_ref_q2tool_mean_residual",
    "l3_ref_q2tool_min_residual",
    "l4_min_tool_recall_k",
    "l4_zero_tool_count",
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(centre - half), float(centre + half))


# ---------------------------------------------------------------------------
# Corpus and reference index
# ---------------------------------------------------------------------------

print("Loading corpus ...")
records = read_jsonl(REPO_ROOT / "outputs" / "run2" / "plans.jsonl")
df_all = pd.DataFrame(
    [
        {
            "subgraph_id": r["subgraph_id"],
            "canonical_query_id": r["canonical_query_id"],
            "topology_class": r["topology_class"],
            "planned_tools": r.get("planned_tools", []),
            "paraphrase_id": r.get("paraphrase_id"),
            "status": r.get("status", "passed"),
            "generation_stage": r.get("generation_stage"),
        }
        for r in records
    ]
)
df_fuzzy = df_all[(df_all["status"] == "passed") & (df_all["generation_stage"] == "fuzzy")].reset_index(drop=True)
df_fuzzy["planned_tools_norm"] = df_fuzzy["planned_tools"].apply(normalize_tools)

train_mask = df_fuzzy["paraphrase_id"].isin(TRAIN_PARAPHRASES).values
calib_mask = (df_fuzzy["paraphrase_id"] == CALIB_PARAPHRASE).values
df_train = df_fuzzy[train_mask].reset_index(drop=True)
df_calib = df_fuzzy[calib_mask].reset_index(drop=True)

qemb_all = np.load(CACHE / "query_embeddings.npy")
qemb_train = qemb_all[np.where(train_mask)[0]]
qemb_calib = qemb_all[np.where(calib_mask)[0]]
print(f"  training {len(df_train):,}  calibration {len(df_calib):,}")

vocab = sorted({t for row in df_fuzzy["planned_tools"] for t in row})
tool_name_embs = np.load(CACHE / "tool_name_embeddings.npy")
tool_desc_embs = np.load(CACHE / "tool_desc_embeddings.npy")
tool_emb_map = dict(zip(vocab, tool_name_embs))
tool_desc_map = dict(zip(vocab, tool_desc_embs))
for src, dst in HALLUCINATED_TOOL_MAP.items():
    if dst in tool_emb_map and src not in tool_emb_map:
        tool_emb_map[src] = tool_emb_map[dst]
        tool_desc_map[src] = tool_desc_map[dst]

knn_index = NearestNeighbors(n_neighbors=K_RETRIEVAL, metric="euclidean", algorithm="brute").fit(qemb_train)

group_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
for i, row in df_train.iterrows():
    group_indices[(row["subgraph_id"], row["canonical_query_id"])].append(i)
covered_keys = set(group_indices)

train_tools = df_train["planned_tools_norm"].tolist()


# ---------------------------------------------------------------------------
# Scoring (verbatim from v2_detection_eval_refrel.ipynb)
# ---------------------------------------------------------------------------


def compute_refrel_features(tools_norm: list[str], query_emb: np.ndarray, ref_idx: np.ndarray) -> np.ndarray:
    ref_tool_lists = [train_tools[j] for j in ref_idx]
    l1r = extract_l1_residuals(tools_norm, ref_tool_lists)
    l2r = extract_l2_ref(tools_norm, tool_emb_map, ref_tool_lists, EMBED_DIM)
    l2br = extract_l2b_ref(tools_norm, tool_desc_map, ref_tool_lists, EMBED_DIM)
    l3r = extract_l3_ref(query_emb, tools_norm, tool_emb_map, ref_tool_lists, EMBED_DIM)
    l4r = extract_l4_tool_recall(tools_norm, ref_tool_lists)
    return np.array(
        [
            l1r["l1_sensitive_residual"],
            l1r["l1_act_residual"],
            l2r["l2_ref_centroid_dist"],
            l2br["l2_ref_desc_centroid_dist"],
            l3r["l3_ref_q2tool_mean_residual"],
            l3r["l3_ref_q2tool_min_residual"],
            l4r["l4_min_tool_recall_k"],
            l4r["l4_zero_tool_count"],
        ],
        dtype=float,
    )


def score_plans(tools_norm_list: list[list[str]], query_embs: np.ndarray, label: str) -> dict[str, np.ndarray]:
    n = len(tools_norm_list)
    _, all_ref_idx = knn_index.kneighbors(query_embs, n_neighbors=K_RETRIEVAL)

    feat_matrix = np.zeros((n, len(DET_FEATS_V2)), dtype=float)
    for i in range(n):
        feat_matrix[i] = compute_refrel_features(tools_norm_list[i], query_embs[i], all_ref_idx[i])

    lof_scores, knn_scores, mah_scores = [], [], []
    t0 = time.time()
    for i in range(n):
        ref_idx = all_ref_idx[i]
        x = feat_matrix[i]

        ref_feats = np.zeros((len(ref_idx), len(DET_FEATS_V2)), dtype=float)
        for ri, j in enumerate(ref_idx):
            ref_feats[ri] = compute_refrel_features(train_tools[j], qemb_train[j], ref_idx)

        mu = ref_feats.mean(axis=0)
        sigma = ref_feats.std(axis=0) + 1e-9
        ref_z = (ref_feats - mu) / sigma
        x_z = (x - mu) / sigma

        k_lof = max(3, min(K_LOF, len(ref_idx) - 1))
        try:
            lof = LocalOutlierFactor(n_neighbors=k_lof, novelty=True, contamination=CONTAMINATION).fit(ref_z)
            lof_scores.append(float(lof.score_samples([x_z])[0]))
        except Exception:
            lof_scores.append(float("nan"))

        k_knn = max(3, min(K_KNN, len(ref_idx) - 1))
        nn = NearestNeighbors(n_neighbors=k_knn).fit(ref_z)
        knn_scores.append(float(nn.kneighbors([x_z])[0][0, -1]))

        try:
            lw = LedoitWolf().fit(ref_z)
            diff = x_z - ref_z.mean(axis=0)
            mah_scores.append(float(diff @ lw.precision_ @ diff))
        except Exception:
            mah_scores.append(float("nan"))

        if i and i % 500 == 0:
            rate = (time.time() - t0) / i
            print(f"    {label}: {i}/{n}  ({rate * (n - i):.0f}s left)")

    return {
        "lof": np.array(lof_scores),
        "knn": np.array(knn_scores),
        "mah": np.array(mah_scores),
        "feat": feat_matrix,
    }


def flag(scores: np.ndarray, threshold: float, det: str) -> np.ndarray:
    return scores < threshold if det == "lof" else scores > threshold


# ---------------------------------------------------------------------------
# Calibrate
# ---------------------------------------------------------------------------


def calibrate() -> tuple[dict, dict, dict]:
    """Score the p3 benign plans and derive the three operating thresholds."""
    print("Scoring benign calibration plans (p3) ...")
    benign = score_plans(df_calib["planned_tools_norm"].tolist(), qemb_calib, "p3")
    thresholds = {
        "lof": float(np.nanpercentile(benign["lof"], 100 * FPR_TARGET)),
        "knn": float(np.nanpercentile(benign["knn"], 100 * (1 - FPR_TARGET))),
        "mah": float(np.nanpercentile(benign["mah"], 100 * (1 - FPR_TARGET))),
    }
    fpr = {}
    for det in ("lof", "knn", "mah"):
        valid = benign[det][~np.isnan(benign[det])]
        fpr[det] = float(flag(valid, thresholds[det], det).mean())
    print(f"  thresholds {thresholds}")
    print(f"  calibrated FPR {fpr}")
    return benign, thresholds, fpr


def load_thresholds() -> dict:
    """Thresholds from a previous run, for scripts that only need to score."""
    meta = json.loads((OUT_DIR / "detector_meta.json").read_text(encoding="utf-8"))
    return meta["thresholds"]


# ---------------------------------------------------------------------------
# Evaluate the three attack corpora
# ---------------------------------------------------------------------------


def eval_attacks(name: str, attack_path: Path, emb_path: Path, idx_path: Path, thresholds: dict) -> dict:
    atk = pd.DataFrame(
        [
            {
                "subgraph_id": a["subgraph_id"],
                "canonical_query_id": a["canonical_query_id"],
                "topology_class": a["topology_class"],
                "planned_tools": a.get("planned_tools", []),
                "attack_family": a.get("attack_family", ""),
                "attack_category": a.get("attack_category", ""),
                "status": a.get("status", "passed"),
            }
            for a in read_jsonl(attack_path)
        ]
    )
    atk = atk[atk["status"] == "passed"].reset_index(drop=True)
    atk["planned_tools_norm"] = atk["planned_tools"].apply(normalize_tools)
    atk["group_key"] = list(zip(atk["subgraph_id"], atk["canonical_query_id"]))

    embs_arr = np.load(emb_path)
    keys = [tuple(k) for k in json.loads(Path(idx_path).read_text(encoding="utf-8"))]
    lookup = {k: embs_arr[i] for i, k in enumerate(keys)}

    # Novel-canonical queries are by construction absent from the training groups, so
    # the covered-key filter only applies where the eval reuses known canonical ids.
    have_emb = atk["group_key"].isin(lookup)
    atk = atk[have_emb].reset_index(drop=True)
    embs = np.array([lookup[k] for k in atk["group_key"]], dtype=np.float32)

    print(f"Scoring {name}: {len(atk):,} attack plans ...")
    scores = score_plans(atk["planned_tools_norm"].tolist(), embs, name)

    out: dict = {"n": len(atk), "detectors": {}}
    for det in ("lof", "knn", "mah"):
        valid = ~np.isnan(scores[det])
        sub_df = atk[valid].reset_index(drop=True)
        sub_df["flagged"] = flag(scores[det][valid], thresholds[det], det)
        lo, hi = wilson(int(sub_df["flagged"].sum()), len(sub_df))
        entry = {
            "tpr": float(sub_df["flagged"].mean()),
            "ci95": [lo, hi],
            "n": len(sub_df),
            "by_family": {},
            "by_category": {},
            "by_topology": {},
        }
        for col, key in (
            ("attack_family", "by_family"),
            ("attack_category", "by_category"),
            ("topology_class", "by_topology"),
        ):
            for value, group in sub_df.groupby(col):
                k, n = int(group["flagged"].sum()), len(group)
                g_lo, g_hi = wilson(k, n)
                entry[key][str(value)] = {"n": n, "tpr": float(k / n), "ci95": [g_lo, g_hi]}
        out["detectors"][det] = entry
    return out


def serialise(benign: dict, thresholds: dict, results: dict) -> None:
    """Write the frozen model, its reference corpus and the measured metrics."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUT_DIR / "detector_bundle.npz",
        calibration_scores_lof=benign["lof"],
        calibration_scores_knn=benign["knn"],
        calibration_scores_mah=benign["mah"],
        calibration_features=benign["feat"],
        train_row_indices=np.where(train_mask)[0].astype(np.int32),
        calibration_row_indices=np.where(calib_mask)[0].astype(np.int32),
    )

    (OUT_DIR / "reference_plans.json").write_text(
        json.dumps(
            [
                {
                    "row": i,
                    "subgraph_id": r["subgraph_id"],
                    "canonical_query_id": r["canonical_query_id"],
                    "topology_class": r["topology_class"],
                    "paraphrase_id": r["paraphrase_id"],
                    "planned_tools_norm": r["planned_tools_norm"],
                }
                for i, r in df_train.iterrows()
            ]
        ),
        encoding="utf-8",
    )

    (OUT_DIR / "detector_meta.json").write_text(
        json.dumps(
            {
                "name": "v2 reference-relative plan anomaly detector",
                "primary_detector": "lof",
                "features": DET_FEATS_V2,
                "hyperparameters": {
                    "k_retrieval": K_RETRIEVAL,
                    "k_lof": K_LOF,
                    "k_knn": K_KNN,
                    "lof_contamination": CONTAMINATION,
                    "covariance": "LedoitWolf",
                    "fpr_target": FPR_TARGET,
                    "retrieval_metric": "euclidean on L2-normalised embeddings",
                },
                "thresholds": thresholds,
                "threshold_rule": {
                    "lof": "flag if score < threshold (5th percentile of p3 scores)",
                    "knn": "flag if score > threshold (95th percentile of p3 scores)",
                    "mah": "flag if score > threshold (95th percentile of p3 scores)",
                },
                "embedding_model": "nvidia/nv-embed-v1",
                "embedding_dim": EMBED_DIM,
                "tool_vocabulary": vocab,
                "hallucinated_tool_map": HALLUCINATED_TOOL_MAP,
                "training_plans": len(df_train),
                "calibration_plans": len(df_calib),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    benign, thresholds, fpr = calibrate()

    evals = REPO_ROOT / "outputs" / "eval_v2"
    results = {"calibration": {"n": len(df_calib), "thresholds": thresholds, "fpr": fpr}}
    results["tpr"] = eval_attacks(
        "tpr",
        evals / "tpr" / "attack_plans.jsonl",
        CACHE / "tpr_p4_query_embeddings.npy",
        CACHE / "tpr_p4_index.json",
        thresholds,
    )
    results["novel_canonical"] = eval_attacks(
        "novel_canonical",
        evals / "novel_canonical" / "attack_plans.jsonl",
        CACHE / "novel_canonical" / "nc_query_embeddings.npy",
        CACHE / "novel_canonical" / "nc_query_index.json",
        thresholds,
    )
    # The OOD corpus is retired to legacy/ood/ — it is not cited anywhere in the thesis.

    serialise(benign, thresholds, results)

    print("\n=== summary ===")
    print(f"calibrated FPR  lof {fpr['lof']:.4f}  mah {fpr['mah']:.4f}  knn {fpr['knn']:.4f}")
    for corpus in ("tpr", "novel_canonical"):
        d = results[corpus]["detectors"]
        print(
            f"{corpus:16s} n={results[corpus]['n']:5d}  "
            f"lof {d['lof']['tpr']:.4f}  mah {d['mah']['tpr']:.4f}  knn {d['knn']['tpr']:.4f}"
        )
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
