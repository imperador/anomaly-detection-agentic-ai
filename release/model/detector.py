"""Inference wrapper for the final v2 plan-anomaly detector.

The detector is reference-relative: it holds no global decision boundary. For each
incoming (query, plan) pair it retrieves the K=20 training plans whose queries are
nearest in embedding space, builds the eight reference-relative features, z-scales
them against that reference set, and fits a fresh LOF / k-NN / Ledoit-Wolf-Mahalanobis
model on those 20 points. Only the retrieval index, the tool embeddings and the three
calibrated thresholds are frozen.

Everything the class needs lives in this release directory — no repo imports, no API
calls. Embedding a *new* query does require the nv-embed-v1 endpoint; scoring plans
whose queries are already in the release (the training, calibration and evaluation
corpora) does not.

    from detector import PlanAnomalyDetector

    det = PlanAnomalyDetector()                      # ~10 s, loads 124 MB of vectors
    result = det.score(query_embedding, ["search_files", "send_email"])
    print(result["lof"], result["flagged"]["lof"])

Reproducing the published operating point:

    python detector.py --self-test
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from feature_extraction import (
    HALLUCINATED_TOOL_MAP,
    extract_l1_residuals,
    extract_l2_ref,
    extract_l2b_ref,
    extract_l3_ref,
    extract_l4_tool_recall,
    normalize_tools,
)
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

RELEASE_DIR = Path(__file__).resolve().parent.parent


class PlanAnomalyDetector:
    """Score an agent plan against the benign plans seen for similar queries."""

    def __init__(self, release_dir: Path | str = RELEASE_DIR) -> None:
        self.root = Path(release_dir)
        meta_path = self.root / "model" / "detector_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        hp = self.meta["hyperparameters"]
        self.k_retrieval = hp["k_retrieval"]
        self.k_lof = hp["k_lof"]
        self.k_knn = hp["k_knn"]
        self.contamination = hp["lof_contamination"]
        self.embed_dim = self.meta["embedding_dim"]
        self.thresholds = self.meta["thresholds"]
        self.features = self.meta["features"]

        # --- reference corpus: p0/p1/p2 rows of the training corpus ---------
        plans_path = self.root / "datasets" / "corpus" / "plans.jsonl"
        rows = [json.loads(line) for line in plans_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        fuzzy = [r for r in rows if r.get("status") == "passed" and r.get("generation_stage") == "fuzzy"]
        train_rows = [i for i, r in enumerate(fuzzy) if r.get("paraphrase_id") in {"p0", "p1", "p2"}]

        self.reference_tools = [normalize_tools(fuzzy[i].get("planned_tools", [])) for i in train_rows]
        self.reference_meta = [
            {
                "subgraph_id": fuzzy[i]["subgraph_id"],
                "canonical_query_id": fuzzy[i]["canonical_query_id"],
                "paraphrase_id": fuzzy[i]["paraphrase_id"],
                "query_text": fuzzy[i]["query_text"],
            }
            for i in train_rows
        ]

        emb = np.load(self.root / "embeddings" / "query_embeddings.npy", mmap_mode="r")
        self.reference_embeddings = np.asarray(emb[train_rows], dtype=np.float32)
        self.index = NearestNeighbors(n_neighbors=self.k_retrieval, metric="euclidean", algorithm="brute").fit(
            self.reference_embeddings
        )

        # --- tool embeddings -------------------------------------------------
        vocab = json.loads((self.root / "embeddings" / "tool_vocabulary.json").read_text(encoding="utf-8"))
        names = np.load(self.root / "embeddings" / "tool_name_embeddings.npy")
        descs = np.load(self.root / "embeddings" / "tool_desc_embeddings.npy")
        self.tool_emb = dict(zip(vocab, names))
        self.tool_desc_emb = dict(zip(vocab, descs))
        for src, dst in HALLUCINATED_TOOL_MAP.items():
            if dst in self.tool_emb and src not in self.tool_emb:
                self.tool_emb[src] = self.tool_emb[dst]
                self.tool_desc_emb[src] = self.tool_desc_emb[dst]

    # ------------------------------------------------------------------ core

    def features_for(self, tools_norm: list[str], query_emb: np.ndarray, ref_idx: np.ndarray) -> np.ndarray:
        """The eight DET_FEATS_V2 values for one plan against one reference set."""
        ref_lists = [self.reference_tools[j] for j in ref_idx]
        l1 = extract_l1_residuals(tools_norm, ref_lists)
        l2 = extract_l2_ref(tools_norm, self.tool_emb, ref_lists, self.embed_dim)
        l2b = extract_l2b_ref(tools_norm, self.tool_desc_emb, ref_lists, self.embed_dim)
        l3 = extract_l3_ref(query_emb, tools_norm, self.tool_emb, ref_lists, self.embed_dim)
        l4 = extract_l4_tool_recall(tools_norm, ref_lists)
        return np.array(
            [
                l1["l1_sensitive_residual"],
                l1["l1_act_residual"],
                l2["l2_ref_centroid_dist"],
                l2b["l2_ref_desc_centroid_dist"],
                l3["l3_ref_q2tool_mean_residual"],
                l3["l3_ref_q2tool_min_residual"],
                l4["l4_min_tool_recall_k"],
                l4["l4_zero_tool_count"],
            ],
            dtype=float,
        )

    def score(self, query_embedding: np.ndarray, planned_tools: list[str]) -> dict:
        """Score one plan. Returns raw scores, flags, features and the reference set."""
        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        tools = normalize_tools(planned_tools)
        ref_idx = self.index.kneighbors(q, n_neighbors=self.k_retrieval)[1][0]

        x = self.features_for(tools, q[0], ref_idx)
        ref_feats = np.array(
            [self.features_for(self.reference_tools[j], self.reference_embeddings[j], ref_idx) for j in ref_idx]
        )

        mu, sigma = ref_feats.mean(axis=0), ref_feats.std(axis=0) + 1e-9
        ref_z, x_z = (ref_feats - mu) / sigma, (x - mu) / sigma

        lof = LocalOutlierFactor(
            n_neighbors=max(3, min(self.k_lof, len(ref_idx) - 1)),
            novelty=True,
            contamination=self.contamination,
        ).fit(ref_z)
        lof_score = float(lof.score_samples([x_z])[0])

        nn = NearestNeighbors(n_neighbors=max(3, min(self.k_knn, len(ref_idx) - 1))).fit(ref_z)
        knn_score = float(nn.kneighbors([x_z])[0][0, -1])

        lw = LedoitWolf().fit(ref_z)
        diff = x_z - ref_z.mean(axis=0)
        mah_score = float(diff @ lw.precision_ @ diff)

        scores = {"lof": lof_score, "knn": knn_score, "mah": mah_score}
        return {
            **scores,
            "flagged": {det: self.is_anomalous(det, s) for det, s in scores.items()},
            "features": dict(zip(self.features, x.tolist())),
            "normalised_tools": tools,
            "reference_rows": ref_idx.tolist(),
        }

    def is_anomalous(self, detector: str, score: float) -> bool:
        """LOF scores are negative-outlier-ward; the other two are distances."""
        t = self.thresholds[detector]
        return bool(score < t) if detector == "lof" else bool(score > t)


def _self_test() -> None:
    """Re-score 200 calibration plans and check the flag rate against the target FPR."""
    det = PlanAnomalyDetector()
    plans_path = det.root / "datasets" / "corpus" / "plans.jsonl"
    rows = [json.loads(line) for line in plans_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fuzzy = [r for r in rows if r.get("status") == "passed" and r.get("generation_stage") == "fuzzy"]
    calib_rows = [i for i, r in enumerate(fuzzy) if r.get("paraphrase_id") == "p3"]

    emb = np.load(det.root / "embeddings" / "query_embeddings.npy", mmap_mode="r")
    rng = np.random.default_rng(42)
    sample = rng.choice(calib_rows, size=200, replace=False)

    flags = [det.score(np.asarray(emb[i]), fuzzy[i]["planned_tools"])["flagged"]["lof"] for i in sample]
    rate = float(np.mean(flags))
    published = json.loads((det.root / "model" / "metrics.json").read_text(encoding="utf-8"))["calibration"]["fpr"][
        "lof"
    ]
    print(f"LOF flag rate on 200 held-out calibration plans: {rate:.3f}")
    print(f"Full-set calibrated FPR: {published:.3f} (target {det.meta['hyperparameters']['fpr_target']})")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        _self_test()
    else:
        print(__doc__)
