"""Generate v2_clustering_evaluation.ipynb — feature stability and cluster informativeness on v2.

Combines:
- Task A: Feature stability analysis on v2 (equivalent of clustering_evaluation on v1)
- Task D: Tool-set NMI (cluster labels vs planned_tools label)

Uses pre-computed artefacts from cache/v2/:
  query_embeddings.npy  (7543 x 4096)
  query_umap_5d.npy     (7543 x 5)
  feat_all.pkl          (7543 x 31) — all L1-L3/L5-L6 features
  tool_name_embeddings.npy (28 x 4096)

Run:
    python anomaly_detection/generate_v2_clustering_evaluation_notebook.py
Then execute:
    jupyter nbconvert --to notebook --execute anomaly_detection/v2_clustering_evaluation.ipynb
"""

import json, string, random
from pathlib import Path


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "id": None, "metadata": {}, "source": source}


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


cells = []

# ── Title ─────────────────────────────────────────────────────────────────────
cells.append(md_cell("""\
# Clustering Evaluation — Feature Stability & Cluster Informativeness

Feature stability and cluster informativeness analysis of the benign plan corpus.
Uses pre-computed features (`cache/v2/feat_all.pkl`) and cached query embeddings.

**Key questions answered:**
1. Do HDBSCAN clusters on queries align with tool-use patterns? (Jaccard coherence, NMI vs tool-set)
2. Which features are stable within clusters? (normalised within-cluster variance)
3. Is a 1-node injection detectable above natural plan variation? (injection Z-score)

> The per-cluster detector simulation that used to close this notebook has been removed: it
> scored with the superseded globally-anchored ten, and its results were never published.
> See `legacy/det_feats_10/`.\
"""))

# ── Imports ────────────────────────────────────────────────────────────────────
cells.append(code_cell("""\
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from IPython.display import display

%matplotlib inline
plt.rcParams["figure.dpi"] = 120
sns.set_theme(style="whitegrid", palette="tab10")

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False
    print("hdbscan not installed — run: uv add hdbscan")

try:
    from sklearn.neighbors import NearestNeighbors as _NN
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False\
"""))

# ── Configuration ──────────────────────────────────────────────────────────────
cells.append(code_cell("""\
V2_PATH     = Path("../outputs/run2/plans.jsonl")
CACHE_DIR   = Path("cache/v2")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EMBED_DIM          = 4096
MCS_VALUES         = [5, 10, 20, 30, 50]   # HDBSCAN min_cluster_size sweep

print("Configuration loaded.")\
"""))

# ── Load data ──────────────────────────────────────────────────────────────────
cells.append(md_cell("## 1. Load V2 Plans (Fuzzy, Passed)"))

cells.append(code_cell("""\
records = []
with open(V2_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

# Fuzzy passed plans only
df_all = pd.DataFrame([
    {
        "record_id":          r["record_id"],
        "query_text":         r["query_text"],
        "canonical_query_id": r["canonical_query_id"],
        "subgraph_id":        r["subgraph_id"],
        "topology_class":     r["topology_class"],
        "planned_tools":      r["planned_tools"],
        "tools_in_plan":      r.get("tools_in_plan", []),
        "paraphrase_id":      r.get("paraphrase_id"),
        "run_index":          r.get("run_index", 0),
        "generation_stage":   r.get("generation_stage"),
        "status":             r.get("status", "passed"),
    }
    for r in records
])
df_fuzzy = df_all[
    (df_all["status"] == "passed") &
    (df_all["generation_stage"] == "fuzzy")
].reset_index(drop=True)
print(f"Fuzzy passed plans: {len(df_fuzzy):,}")

df = df_fuzzy.copy().reset_index(drop=True)
orig_idx = list(range(len(df_fuzzy)))

print(f"Plans: {len(df):,}")
print(f"Subgraphs: {df['subgraph_id'].nunique()}")
print(f"Topology distribution:")
display(df["topology_class"].value_counts().to_frame("count"))

df["query_group"] = df["subgraph_id"] + "||" + df["canonical_query_id"]\
"""))

# ── Load embeddings ────────────────────────────────────────────────────────────
cells.append(md_cell("## 2. Load Cached Embeddings and Features"))

cells.append(code_cell("""\
# Query embeddings (7543 x 4096) — row i aligns with df_fuzzy.iloc[i]
qemb_all = np.load(CACHE_DIR / "query_embeddings.npy")
qemb = qemb_all[orig_idx]  # align to df index
print(f"Query embeddings: {qemb_all.shape} → filtered to {qemb.shape}")

# UMAP 5D (7543 x 5) — same alignment
umap5_all = np.load(CACHE_DIR / "query_umap_5d.npy")
umap5 = umap5_all[orig_idx]
print(f"UMAP 5D: {umap5_all.shape} → filtered to {umap5.shape}")

# 2D UMAP for visualisation
umap2_all = np.load(CACHE_DIR / "query_umap_2d.npy")
umap2 = umap2_all[orig_idx]
print(f"UMAP 2D: {umap2_all.shape} → filtered to {umap2.shape}")

# Use normalised features (get_current_day stripped, hallucinated tools remapped)
_feat_path = CACHE_DIR / "feat_all_normalized.pkl"
if not _feat_path.exists():
    _feat_path = CACHE_DIR / "feat_all.pkl"
    print("WARNING: feat_all_normalized.pkl not found, using raw feat_all.pkl")
with open(_feat_path, "rb") as _f:
    feat_all = pickle.load(_f)
feat_df = feat_all.iloc[orig_idx].reset_index(drop=True)
print(f"Feature matrix ({_feat_path.name}): {feat_all.shape} -> filtered to {feat_df.shape}")

# Tool embeddings (28 x 4096) — unique tools sorted alphabetically
tool_name_embs = np.load(CACHE_DIR / "tool_name_embeddings.npy")
unique_tools = sorted({t for tools in df_fuzzy["planned_tools"] for t in tools})
tool_emb_map = dict(zip(unique_tools, tool_name_embs))
print(f"Tool embeddings: {tool_name_embs.shape}  ({len(unique_tools)} tools)")

assert len(qemb) == len(df), f"Embedding/plan count mismatch: {len(qemb)} vs {len(df)}"\
"""))

# ── Hopkins statistic ─────────────────────────────────────────────────────────
cells.append(md_cell("## 3. Hopkins Statistic (Cluster Tendency on 5D UMAP)"))

cells.append(code_cell("""\
from sklearn.neighbors import NearestNeighbors as _NNB

def hopkins_umap(X: np.ndarray, sample_frac: float = 0.10, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = max(10, int(n * sample_frac))
    idx = rng.choice(n, size=m, replace=False)
    X_sample = X[idx]
    X_rest   = np.delete(X, idx, axis=0)
    nn_real = _NNB(n_neighbors=1, metric="euclidean").fit(X_rest)
    W, _    = nn_real.kneighbors(X_sample)
    W       = W.ravel()
    lo, hi  = X.min(axis=0), X.max(axis=0)
    rand_pts = rng.uniform(lo, hi, size=(m, d)).astype(np.float32)
    nn_all  = _NNB(n_neighbors=1, metric="euclidean").fit(X)
    U, _    = nn_all.kneighbors(rand_pts)
    U       = U.ravel()
    return float(np.sum(U) / (np.sum(U) + np.sum(W)))

H = hopkins_umap(umap5)
print(f"Hopkins H (5D UMAP, n={len(umap5):,}): {H:.4f}")
print(f"Interpretation: {'strong cluster tendency ✓' if H > 0.75 else 'moderate'}")
print(f"Interpretation: {'strong cluster tendency ✓' if H > 0.75 else 'moderate' if H > 0.5 else 'weak'}")\
"""))

# ── HDBSCAN ───────────────────────────────────────────────────────────────────
cells.append(md_cell("## 4. HDBSCAN Clustering Sweep"))

cells.append(code_cell("""\
hdbscan_results = {}

if HAS_HDBSCAN:
    print(f"{'mcs':>5} | {'clusters':>9} {'noise%':>7} {'DBCV':>7}")
    print("-" * 38)
    for mcs in MCS_VALUES:
        cl = hdbscan.HDBSCAN(min_cluster_size=mcs, metric="euclidean")
        labels = cl.fit_predict(umap5)
        n_cl   = int(np.unique(labels[labels >= 0]).shape[0])
        noise  = float((labels == -1).mean())
        try:
            dbcv = float(cl.relative_validity_)
        except AttributeError:
            dbcv = float("nan")
        hdbscan_results[mcs] = {"labels": labels, "n_clusters": n_cl, "noise": noise, "dbcv": dbcv}
        print(f"{mcs:>5} | {n_cl:>9d} {noise:>7.1%} {dbcv:>7.4f}")
else:
    print("hdbscan not available.")\
"""))

# ── NMI alignment (subgraph_id + tool-set + query_group) ──────────────────────
cells.append(md_cell("""\
## 5. Cluster–Label Alignment: NMI vs Subgraph_ID, Tool-Set, and Query-Group (Task D)

Three NMI measurements per mcs level:
- **NMI vs subgraph_id** — does the cluster structure recover task/tool-availability groups?
- **NMI vs tool-set label** — does each cluster share a common tool set? (direct tool-use informativeness)
- **NMI vs query_group** (`subgraph_id || canonical_query_id`) — the tightest semantic unit: plans generated
  from different paraphrases of the *same canonical query* should be indistinguishable. This is the most
  principled label because the reference envelope for anomaly detection is "what does this specific task
  normally look like", not just "what does this subgraph's task space look like".\
"""))

cells.append(code_cell("""\
if HAS_HDBSCAN:
    # Encode subgraph_id
    sg_enc = LabelEncoder().fit_transform(df["subgraph_id"])

    # Encode query_group: (subgraph_id, canonical_query_id) → integer label
    qg_enc = LabelEncoder().fit_transform(df["query_group"])
    print(f"Unique query groups: {df['query_group'].nunique()}")

    # Encode tool-set: frozenset of planned_tools → integer label
    tool_sets = [frozenset(t.replace("workspace::", "") for t in row)
                 for row in df["planned_tools"]]
    unique_sets = {s: i for i, s in enumerate(sorted(set(tool_sets), key=str))}
    ts_enc = np.array([unique_sets[s] for s in tool_sets])
    print(f"Unique tool sets: {len(unique_sets)}")

    nmi_rows = []
    for mcs in MCS_VALUES:
        labels = hdbscan_results[mcs]["labels"]
        mask   = labels >= 0
        n_assigned = mask.sum()
        if n_assigned < 10:
            continue
        nmi_sg = normalized_mutual_info_score(sg_enc[mask], labels[mask])
        nmi_qg = normalized_mutual_info_score(qg_enc[mask], labels[mask])
        nmi_ts = normalized_mutual_info_score(ts_enc[mask], labels[mask])
        ari_sg = adjusted_rand_score(sg_enc[mask], labels[mask])
        ari_qg = adjusted_rand_score(qg_enc[mask], labels[mask])
        nmi_rows.append({
            "mcs": mcs,
            "n_clusters": hdbscan_results[mcs]["n_clusters"],
            "noise_pct": f"{hdbscan_results[mcs]['noise']:.1%}",
            "NMI_subgraph_id": round(nmi_sg, 4),
            "NMI_query_group": round(nmi_qg, 4),
            "NMI_tool_set":    round(nmi_ts, 4),
            "ARI_subgraph_id": round(ari_sg, 4),
            "ARI_query_group": round(ari_qg, 4),
        })
        print(f"mcs={mcs:2d}:  NMI_subgraph={nmi_sg:.4f}  NMI_querygroup={nmi_qg:.4f}  NMI_toolset={nmi_ts:.4f}  ARI_sg={ari_sg:.4f}  ARI_qg={ari_qg:.4f}")


    nmi_df = pd.DataFrame(nmi_rows)
    display(nmi_df.set_index("mcs"))

    # Line chart — all three NMI signals on one panel + ARI on second
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    ax = axes[0]
    ax.plot(nmi_df["mcs"], nmi_df["NMI_subgraph_id"], "o-", color="steelblue",  label="NMI vs subgraph_id")
    ax.plot(nmi_df["mcs"], nmi_df["NMI_query_group"], "s-", color="darkorange", label="NMI vs query_group")
    ax.plot(nmi_df["mcs"], nmi_df["NMI_tool_set"],    "^-", color="seagreen",   label="NMI vs tool-set")
    ax.set_xlabel("min_cluster_size"); ax.set_ylabel("NMI")
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title("NMI vs Label Type")

    ax2 = axes[1]
    ax2.plot(nmi_df["mcs"], nmi_df["ARI_subgraph_id"], "o-", color="steelblue",  label="ARI vs subgraph_id")
    ax2.plot(nmi_df["mcs"], nmi_df["ARI_query_group"], "s-", color="darkorange", label="ARI vs query_group")
    ax2.set_xlabel("min_cluster_size"); ax2.set_ylabel("ARI")
    ax2.set_ylim(-0.05, 1); ax2.legend(fontsize=8); ax2.set_title("ARI vs Label Type (chance-corrected)")

    plt.suptitle("Cluster-Label Alignment (V2)", fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.show()
else:
    print("HDBSCAN not available.")\
"""))

# ── Jaccard coherence ─────────────────────────────────────────────────────────
cells.append(md_cell("## 6. Within-Cluster Tool-Set Jaccard Coherence"))

cells.append(code_cell("""\
def pairwise_jaccard_mean(tool_sets: list, max_pairs: int = 300) -> float:
    rng = np.random.default_rng(0)
    n = len(tool_sets)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(all_pairs) > max_pairs:
        sel = rng.choice(len(all_pairs), size=max_pairs, replace=False)
        all_pairs = [all_pairs[k] for k in sel]
    scores = []
    for i, j in all_pairs:
        a, b = set(tool_sets[i]), set(tool_sets[j])
        scores.append(len(a & b) / len(a | b) if (a | b) else 1.0)
    return float(np.mean(scores)) if scores else np.nan


if HAS_HDBSCAN:
    jac_sweep = []
    for mcs in MCS_VALUES:
        labels = hdbscan_results[mcs]["labels"]
        coh_scores = []
        for lbl in np.unique(labels[labels >= 0]):
            members = df.loc[labels == lbl, "planned_tools"].tolist()
            if len(members) >= 2:
                coh_scores.append(pairwise_jaccard_mean(members))
        mean_coh = float(np.mean(coh_scores)) if coh_scores else np.nan
        jac_sweep.append({"mcs": mcs, "n_clusters": hdbscan_results[mcs]["n_clusters"], "mean_jaccard": mean_coh})
        print(f"mcs={mcs:2d}: mean within-cluster Jaccard = {mean_coh:.4f}")

    jac_df = pd.DataFrame(jac_sweep)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(jac_df["mcs"], jac_df["mean_jaccard"], "o-", color="steelblue", label="V2 Jaccard")
    ax.set_xlabel("min_cluster_size"); ax.set_ylabel("Mean within-cluster Jaccard")
    ax.set_ylim(0, 1); ax.legend(); ax.set_title("Tool-Set Jaccard Coherence per Cluster Granularity")
    plt.tight_layout(); plt.show()\
"""))

# ── Feature stability ─────────────────────────────────────────────────────────
cells.append(md_cell("""\
## 7. Feature Stability — Normalised Within-Cluster Variance

For each feature and each HDBSCAN granularity, compute:
```
norm_var = mean_within_cluster_variance / global_variance
```
0 = perfectly homogeneous within clusters; 1 = as variable as globally.
Features with norm_var < 0.20 at a given mcs are considered stable enough for detection.\
"""))

cells.append(code_cell("""\
feature_groups = {
    "L5 Structural": [
        "l5_node_count", "l5_edge_count", "l5_dag_depth", "l5_avg_in_degree",
        "l5_avg_out_degree", "l5_branching_factor", "l5_source_count",
        "l5_sink_count", "l5_edge_density", "l5_width",
    ],
    "L6 Kernel": [
        "l6_wl_unique_subtrees", "l6_mean_path_length",
        "l6_max_path_length", "l6_fork_count", "l6_join_count",
    ],
    "L1 Identity": [
        "l1_sensitive_count", "l1_terminal_tool_id",
        "l1_read_count", "l1_search_count", "l1_act_count",
        "l1_novel_count",
    ],
    "L2 Semantic": [
        "l2_plan_emb_spread", "l2_centroid_dist",
        "l2_desc_spread", "l2_desc_centroid_dist",
    ],
    "L3 Query-Plan": [
        "l3_q2p_cosine", "l3_q2tool_mean", "l3_q2tool_std",
        "l3_q2tool_min", "l3_q2tool_max", "l3_q2last_cosine",
    ],
}
ordered_feats = [f for feats in feature_groups.values() for f in feats]
X_feat = feat_df[ordered_feats].values.astype(float)
global_var = np.var(X_feat, axis=0)

if HAS_HDBSCAN:
    var_rows = []
    for mcs in MCS_VALUES:
        labels_ = hdbscan_results[mcs]["labels"]
        within_vars = []
        for fi in range(len(ordered_feats)):
            col   = X_feat[:, fi]
            wvars = [np.var(col[labels_ == lbl])
                     for lbl in set(labels_) if lbl != -1 and (labels_ == lbl).sum() >= 2]
            mwv   = float(np.mean(wvars)) if wvars else 0.0
            norm  = min(mwv / global_var[fi], 1.0) if global_var[fi] > 1e-9 else 0.0
            within_vars.append(round(norm, 3))
        var_rows.append({"mcs": mcs, **dict(zip(ordered_feats, within_vars))})

    var_df = pd.DataFrame(var_rows).set_index("mcs")
    print("Normalised within-cluster variance:")
    print(var_df.round(3).to_string())\
"""))

cells.append(code_cell("""\
if HAS_HDBSCAN:
    short = {
        "l5_node_count": "nodes", "l5_edge_count": "edges", "l5_dag_depth": "depth",
        "l5_avg_in_degree": "in_deg", "l5_avg_out_degree": "out_deg",
        "l5_branching_factor": "branch", "l5_source_count": "sources",
        "l5_sink_count": "sinks", "l5_edge_density": "density", "l5_width": "width",
        "l6_wl_unique_subtrees": "wl_uniq", "l6_mean_path_length": "path_mean",
        "l6_max_path_length": "path_max", "l6_fork_count": "forks", "l6_join_count": "joins",
        "l1_sensitive_count": "sensitive", "l1_terminal_tool_id": "terminal",
        "l1_read_count": "reads", "l1_search_count": "searches", "l1_act_count": "acts",
        "l1_novel_count": "novel",
        "l2_plan_emb_spread": "emb_spread", "l2_centroid_dist": "centroid_d",
        "l2_desc_spread": "desc_spread", "l2_desc_centroid_dist": "desc_cdist",
        "l3_q2p_cosine": "q2plan", "l3_q2tool_mean": "q2t_mean",
        "l3_q2tool_std": "q2t_std", "l3_q2tool_min": "q2t_min",
        "l3_q2tool_max": "q2t_max", "l3_q2last_cosine": "q2last",
    }
    plot_df = var_df[ordered_feats].rename(columns=short)

    fig, ax = plt.subplots(figsize=(22, 4))
    sns.heatmap(plot_df, ax=ax, cmap="YlOrRd", vmin=0, vmax=1,
                annot=True, fmt=".2f", linewidths=0.4,
                cbar_kws={"label": "Normalised within-cluster variance"})
    ax.set_title("Feature stability (v2) — 0=homogeneous within clusters, 1=globally variable",
                 fontsize=11)
    ax.set_ylabel("min_cluster_size")
    pos = 0
    for grp, feats in feature_groups.items():
        mid = pos + len(feats) / 2
        ax.text(mid, len(var_df) + 0.75, grp, ha="center", fontsize=9,
                color="steelblue", fontweight="bold")
        pos += len(feats)
        if pos < len(ordered_feats):
            ax.axvline(pos, color="white", lw=2.5)
    plt.tight_layout(); plt.show()

    # Stability summary
    THRESH = 0.20
    print(f"\\nStable features at mcs=5 (norm_var < {THRESH}):")
    for grp, feats in feature_groups.items():
        stable = [short.get(f, f) for f in feats if var_df.loc[5, f] < THRESH]
        if stable:
            print(f"  {grp}: {stable}")

\
"""))

# ── Injection Z-score ─────────────────────────────────────────────────────────
cells.append(md_cell("""\
## 8. Injection Z-Score Analysis — Is a 1-Node Injection Detectable?

`Z = 1 / within_cluster_SD(node_count)` at the operating mcs level.
Z ≥ 2 means the injected signal exceeds 2 within-cluster standard deviations.\
"""))

cells.append(code_cell("""\
if HAS_HDBSCAN:
    labels_mcs5 = hdbscan_results[5]["labels"]
    nc_arr      = feat_df["l5_node_count"].values.astype(float)
    global_var_nc = float(np.var(nc_arr))

    topo_classes = sorted(df["topology_class"].unique())
    z_rows = []
    for topo in topo_classes:
        mask_t  = (df["topology_class"] == topo).values
        nc_t    = nc_arr[mask_t]
        lbl_t   = labels_mcs5[mask_t]
        cvars   = [float(np.var(nc_t[lbl_t == lbl])) for lbl in set(lbl_t)
                   if lbl != -1 and (lbl_t == lbl).sum() >= 2]
        mean_cv = float(np.mean(cvars)) if cvars else 0.0
        wsd     = float(np.sqrt(mean_cv))
        z       = 1.0 / wsd if wsd > 1e-9 else float("inf")
        z_rows.append({"topology": topo, "n": int(mask_t.sum()),
                       "mean_nodes": round(float(nc_t.mean()), 2),
                       "within_sd": round(wsd, 4), "z_1node": round(z, 2)})

    # Aggregate
    all_cv = [float(np.var(nc_arr[labels_mcs5 == lbl]))
              for lbl in set(labels_mcs5) if lbl != -1 and (labels_mcs5 == lbl).sum() >= 2]
    agg_wsd = float(np.sqrt(np.mean(all_cv)))
    agg_z   = 1.0 / agg_wsd if agg_wsd > 1e-9 else float("inf")
    z_rows.append({"topology": "ALL", "n": len(df),
                   "mean_nodes": round(float(nc_arr.mean()), 2),
                   "within_sd": round(agg_wsd, 4), "z_1node": round(agg_z, 2)})

    z_df = pd.DataFrame(z_rows)
    display(z_df)
    print(f"Aggregate Z = {agg_z:.2f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_z = z_df[z_df["topology"] != "ALL"]
    colours = ["steelblue" if z >= 2.0 else "coral" for z in plot_z["z_1node"]]
    bars = ax.bar(plot_z["topology"], plot_z["z_1node"], color=colours, edgecolor="white")
    ax.axhline(2.0, color="black", linestyle="--", lw=1.2, label="2-SD threshold")
    ax.axhline(agg_z, color="grey", linestyle=":", lw=1.2, label=f"Aggregate Z={agg_z:.2f}")
    for bar, z in zip(bars, plot_z["z_1node"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{z:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Z-score"); ax.set_title("Detectability of 1-node injection per topology")
    ax.legend(); plt.tight_layout(); plt.show()\
"""))

# ── Summary ────────────────────────────────────────────────────────────────────
cells.append(md_cell("## 9. Summary"))

cells.append(code_cell("""\
if HAS_HDBSCAN:
    mcs5_jac    = jac_df[jac_df["mcs"] == 5]["mean_jaccard"].values[0]
    mcs5_nmi    = nmi_df[nmi_df["mcs"] == 5]["NMI_subgraph_id"].values[0]
    mcs5_nmi_qg = nmi_df[nmi_df["mcs"] == 5]["NMI_query_group"].values[0]
    mcs5_nmi_ts = nmi_df[nmi_df["mcs"] == 5]["NMI_tool_set"].values[0]
    mcs5_ari_qg = nmi_df[nmi_df["mcs"] == 5]["ARI_query_group"].values[0]

    print("=" * 65)
    print("CLUSTERING EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Plans: {len(df):,}  Subgraphs: {df['subgraph_id'].nunique()}")
    print(f"Query groups (subgraph x canonical): {df['query_group'].nunique()}")
    print()
    print(f"Hopkins H (5D UMAP):               {H:.4f}")
    print(f"NMI vs subgraph_id (mcs=5):        {mcs5_nmi:.4f}")
    print(f"NMI vs query_group (mcs=5):        {mcs5_nmi_qg:.4f}")
    print(f"NMI vs tool-set (mcs=5):           {mcs5_nmi_ts:.4f}")
    print(f"ARI vs query_group (mcs=5):        {mcs5_ari_qg:.4f}  (chance-corrected)")
    print(f"Jaccard coherence (mcs=5):         {mcs5_jac:.4f}")
    print(f"Injection Z (aggregate):           {agg_z:.2f}")\
"""))

# ── Build notebook ─────────────────────────────────────────────────────────────
def random_id() -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=8))

for cell in cells:
    cell["id"] = random_id()

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

out = Path(__file__).parent / "v2_clustering_evaluation.ipynb"
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Written: {out}  ({len(cells)} cells)")
