"""Recompute v2 feature cache with normalised planned_tools.

Applies normalize_tools() (strip get_current_day, map hallucinated tool names)
to every v2 fuzzy passed plan before computing features, then saves:

  cache/v2/feat_all_normalized.pkl   — (7543 x 31) DataFrame, same schema as
                                        feat_all.pkl but with clean tool lists

Run:
    python anomaly_detection/recompute_v2_features.py

Only features that depend on planned_tools are recomputed; the structural L5/L6
features (which use the dag field directly) are re-used from the existing cache
to avoid redundant computation of the stable-but-not-used features.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Allow importing feature_extraction from this directory
sys.path.insert(0, str(Path(__file__).parent))
from feature_extraction import (
    normalize_tools,
    extract_l1_l5_l6,
    extract_l2,
    extract_l2b,
    extract_l3,
    count_novel_tools,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

V2_PATH   = Path(__file__).parent.parent / "outputs" / "run2" / "plans.jsonl"
CACHE_DIR = Path(__file__).parent / "cache" / "v2"
OUT_PATH  = CACHE_DIR / "feat_all_normalized.pkl"
EMBED_DIM = 4096

# ---------------------------------------------------------------------------
# Load v2 plans
# ---------------------------------------------------------------------------

print("Loading v2 plans …")
records = [json.loads(l) for l in V2_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
df_all = pd.DataFrame([{
    "record_id":        r["record_id"],
    "query_text":       r["query_text"],
    "canonical_query_id": r["canonical_query_id"],
    "subgraph_id":      r["subgraph_id"],
    "topology_class":   r["topology_class"],
    "planned_tools":    r.get("planned_tools", []),
    "dag":              r.get("dag", {}),
    "generation_stage": r.get("generation_stage"),
    "status":           r.get("status", "passed"),
} for r in records])

df = df_all[
    (df_all["status"] == "passed") &
    (df_all["generation_stage"] == "fuzzy")
].copy().reset_index(drop=True)
print(f"  Fuzzy passed plans: {len(df):,}")

# Apply tool normalisation
df["planned_tools_norm"] = df["planned_tools"].apply(normalize_tools)

# Sanity check
n_changed = (df["planned_tools"] != df["planned_tools_norm"]).sum()
n_stripped = sum(
    len(orig) - len(norm)
    for orig, norm in zip(df["planned_tools"], df["planned_tools_norm"])
)
print(f"  Plans with at least one change: {n_changed:,}")
print(f"  Total tool occurrences removed/remapped: {n_stripped:,}")

# Show normalisation effect on hallucinated tools
from collections import Counter
before = Counter(t for row in df["planned_tools"] for t in row)
after  = Counter(t for row in df["planned_tools_norm"] for t in row)

from feature_extraction import SPURIOUS_TOOLS, HALLUCINATED_TOOL_MAP
print("\nNormalisation summary:")
print(f"  get_current_day: {before.get('get_current_day',0):,} -> {after.get('get_current_day',0):,} (stripped)")
for src, dst in HALLUCINATED_TOOL_MAP.items():
    b = before.get(src, 0)
    a_src = after.get(src, 0)
    a_dst = after.get(dst, 0)
    print(f"  {src}: {b:,} -> mapped to {dst} (residual={a_src}, dst_count={a_dst})")

# ---------------------------------------------------------------------------
# Load cached embeddings
# ---------------------------------------------------------------------------

print("\nLoading cached tool embeddings …")
unique_tools_orig = sorted({t for row in df["planned_tools"] for t in row})
tool_name_embs    = np.load(CACHE_DIR / "tool_name_embeddings.npy")
tool_desc_embs    = np.load(CACHE_DIR / "tool_desc_embeddings.npy")
tool_emb_map_orig = dict(zip(unique_tools_orig, tool_name_embs))
tool_desc_map_orig = dict(zip(unique_tools_orig, tool_desc_embs))

# Build extended map: hallucinated tools inherit their target's embedding,
# normalised tools use the valid tool's embedding (already populated above).
# After normalisation, only valid tools appear in planned_tools_norm, so
# tool_emb_map_orig already has everything needed — just alias for clarity.
tool_emb_map  = tool_emb_map_orig
tool_desc_map = tool_desc_map_orig

# Add mappings for hallucinated → target (for L2/L3 on normalised lists)
for src, dst in HALLUCINATED_TOOL_MAP.items():
    if dst in tool_emb_map and src not in tool_emb_map:
        tool_emb_map[src]  = tool_emb_map[dst]
        tool_desc_map[src] = tool_desc_map[dst]

# Load existing feat_all for L5/L6 (reuse, not affected by tool name normalisation)
print("Loading existing feat_all.pkl for L5/L6 reuse …")
with open(CACHE_DIR / "feat_all.pkl", "rb") as f:
    feat_old = pickle.load(f)

# ---------------------------------------------------------------------------
# Compute L1/L2/L3 on normalised tool lists
# ---------------------------------------------------------------------------

print("\nComputing L1 features on normalised tool lists …")
l1_rows = []
for _, row in df.iterrows():
    feats = extract_l1_l5_l6(row["dag"], row["planned_tools_norm"])
    l1_rows.append(feats)
l1_df_raw = pd.DataFrame(l1_rows)

# Encode terminal_tool_id globally on normalised vocabulary
le = LabelEncoder()
l1_df_raw["l1_terminal_tool_id"] = le.fit_transform(l1_df_raw["_terminal_str"].fillna(""))
l1_df_raw.drop(columns=["_terminal_str"], inplace=True)

# Novel count (zero for all benign; still computed for completeness)
benign_vocab = set(t for row in df["planned_tools_norm"] for t in row)
l1_df_raw["l1_novel_count"] = [
    count_novel_tools(row, benign_vocab)
    for row in df["planned_tools_norm"]
]

print("  Done. Sample l1_read_count stats (before vs after normalisation):")
print(f"    Before: mean={feat_old['l1_read_count'].mean():.3f}  std={feat_old['l1_read_count'].std():.3f}  max={feat_old['l1_read_count'].max():.0f}")
print(f"    After:  mean={l1_df_raw['l1_read_count'].mean():.3f}  std={l1_df_raw['l1_read_count'].std():.3f}  max={l1_df_raw['l1_read_count'].max():.0f}")

print("Computing L2 features on normalised tool lists …")
# Global centroid from normalised training set (use ALL plans as proxy, same as v1)
all_plan_vecs = np.array([
    np.mean([tool_emb_map[t] for t in row if t in tool_emb_map], axis=0)
    if row else np.zeros(EMBED_DIM)
    for row in df["planned_tools_norm"]
], dtype=np.float32)
gc_norm = all_plan_vecs.mean(axis=0)
gc_norm /= np.linalg.norm(gc_norm) + 1e-9

all_desc_vecs = np.array([
    np.mean([tool_desc_map[t] for t in row if t in tool_desc_map], axis=0)
    if row else np.zeros(EMBED_DIM)
    for row in df["planned_tools_norm"]
], dtype=np.float32)
gdc_norm = all_desc_vecs.mean(axis=0)
gdc_norm /= np.linalg.norm(gdc_norm) + 1e-9

l2_rows  = [extract_l2(row,  tool_emb_map,  gc_norm,  EMBED_DIM) for row in df["planned_tools_norm"]]
l2b_rows = [extract_l2b(row, tool_desc_map, gdc_norm, EMBED_DIM) for row in df["planned_tools_norm"]]
l2_df  = pd.DataFrame(l2_rows)
l2b_df = pd.DataFrame(l2b_rows)

print("Computing L3 features on normalised tool lists …")
qemb_all = np.load(CACHE_DIR / "query_embeddings.npy")
l3_rows = [
    extract_l3(qemb_all[i], df.at[i, "planned_tools_norm"], tool_emb_map, EMBED_DIM)
    for i in range(len(df))
]
l3_df = pd.DataFrame(l3_rows)

# ---------------------------------------------------------------------------
# Assemble full feature DataFrame
# ---------------------------------------------------------------------------

# L5/L6 columns from existing cache (unchanged — structural features use dag)
l5l6_cols = [c for c in feat_old.columns if c.startswith("l5_") or c.startswith("l6_")]
feat_norm = pd.concat([
    feat_old[l5l6_cols].reset_index(drop=True),
    l1_df_raw[[c for c in l1_df_raw.columns if c.startswith("l1_")]],
    l2_df,
    l2b_df,
    l3_df,
], axis=1)

# Preserve original column order from feat_all.pkl
orig_cols = feat_old.columns.tolist()
feat_norm = feat_norm[[c for c in orig_cols if c in feat_norm.columns]]

print(f"\nNormalised feature matrix: {feat_norm.shape}")
print(feat_norm.describe().round(3).to_string())

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

feat_norm.to_pickle(OUT_PATH)
print(f"\nSaved -> {OUT_PATH}")
