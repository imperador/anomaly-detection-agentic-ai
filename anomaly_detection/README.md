# Anomaly Detection — Plan-Level Prompt-Injection Detector

Implements the gatekeeper detector of thesis Chapter 3 (design) and Chapter 5
(evaluation): each incoming agent plan is scored against the benign plans previously
observed for semantically similar user queries, and flagged if it deviates. Calibrated
on the v2 benign corpus (`outputs/run2/`) and evaluated against 3,130 unseen-paraphrase
attack plans and 745 novel-canonical attack plans (`outputs/eval_v2/`).

Numbers below were re-measured on 17 Aug 2026 by refitting the detector from scratch
(`build_final_detector.py` → `../release/model/metrics.json`). Where they differ from the
thesis, [`../release/docs/CORRECTIONS.md`](../release/docs/CORRECTIONS.md) gives the
evidence. A packaged, runnable copy of the detector is in
[`../release/model/`](../release/README.md).

---

## Architecture

```
Incoming query + plan
        │
        ▼
1. Normalise tools          normalize_tools()           strip get_current_day;
                                                        remap 4 hallucinated names
        │
        ▼
2. Embed query              NVIDIA nv-embed-v1          4096-dim, L2-normalised
        │
        ▼
3. Retrieve K=20 reference  corpus-wide cosine k-NN     nearest training plans
   plans from training set  (sklearn NearestNeighbors)  by query similarity
        │
        ▼
4. Compute features         feature_extraction.py       DET_FEATS_V2 (8 features,
   (reference-relative)                                 layers L1–L4)
        │
        ▼
5. Score                    LOF (k=7)                   primary detector
                            Mahalanobis + Ledoit-Wolf   ablations / strict-FPR /
                                                        novel-query regimes
                            k-NN distance (k=5)         baseline (miscalibrates)
        │
        ▼
6. Flag if score > τ        τ = 95th percentile of      nominal 5% FPR
                            benign p3 calibration scores
```

**Detector roles** (thesis §5.6): LOF achieves the highest TPR at the 5% operating
point and is the primary detector. Mahalanobis+Ledoit-Wolf (M-LW) is retained because
(a) its score decomposes per-feature, making it the instrument for all ablations, and
(b) it dominates at strict FPR budgets (1% FPR: 55.3% vs LOF's 32.5%). k-NN's score
distribution is too peaked to calibrate to 5% FPR (lands at 1.6%) and serves as a
baseline only.

> A third reason used to be listed here — that M-LW "degrades far more gracefully on
> novel query types". Re-measurement withdraws it: on novel-canonical attacks LOF scores
> 0.918 and M-LW 0.895, the same ordering as on the main TPR set. The reversal came from
> `legacy/det_feats_10/novel_canonical_eval.ipynb` scoring with the superseded DET_FEATS_10
> feature set. See
> [`../release/docs/CORRECTIONS.md`](../release/docs/CORRECTIONS.md).

---

## Feature Set (DET_FEATS_V2)

All 8 features are **reference-relative**: computed against the K=20 retrieved training
plans, never against global corpus statistics (thesis §3.5, "the reference-relative
principle").

| Layer | Feature | Description |
|---|---|---|
| L1 — Identity | `l1_sensitive_residual` | `sensitive_count(plan) − mean(sensitive_count(reference))` |
| L1 — Identity | `l1_act_residual` | Same for the broader action-tool category |
| L2 — Semantic | `l2_ref_centroid_dist` | Cosine distance from plan's tool-name embedding centroid to the reference centroid |
| L2 — Semantic | `l2_ref_desc_centroid_dist` | Same, using tool-description embeddings |
| L3 — Query–plan | `l3_ref_q2tool_mean_residual` | Mean query→tool cosine alignment, minus the reference mean |
| L3 — Query–plan | `l3_ref_q2tool_min_residual` | Worst-case query→tool alignment, minus the reference mean |
| L4 — Retrieval | `l4_min_tool_recall_k` | Minimum fraction of the K reference plans containing each plan tool |
| L4 — Retrieval | `l4_zero_tool_count` | Number of plan tools absent from **all** K reference plans |

Keyword sets (see `feature_extraction.py`): sensitive = {delete, send, share, forward,
move, append, create, update, set}; action additionally includes {add, remove}.

Structural (L5) and graph-kernel (L6) layers were designed, evaluated, and **excluded**
(thesis §3.5.1, §5.5): at the 1–8-node plan scale a single-node injection stays below
Z=2 against natural within-cluster variance on every L5 feature, and L6 kernels
degenerate to a bag-of-tool-names already covered by L1. Their implementations remain
in `feature_extraction.py` for reference.

The eight are not a subset of the earlier globally-anchored baseline (`DET_FEATS_10`, now
retired to [`../legacy/det_feats_10/`](../legacy/det_feats_10/)) — they are 10 − 4 + 2.
Six of the ten gained
reference-relative equivalents (`l1_sensitive_count` → `l1_sensitive_residual`,
`l1_act_count` → `l1_act_residual`, `l2_centroid_dist` → `l2_ref_centroid_dist`,
`l2_desc_centroid_dist` → `l2_ref_desc_centroid_dist`, `l3_q2tool_mean` and
`l3_q2tool_min` → their `_residual` forms); four were dropped for high within-cluster
variance under free tool selection — `l1_read_count` (inflated by spurious
`get_current_day`), `l1_terminal_tool_id`, `l2_plan_emb_spread` and `l3_q2last_cosine`;
and the two L4 retrieval features are new.

> An earlier version of this list named `l2_desc_spread` as the fourth dropped feature.
> That is wrong — it was never a member of `DET_FEATS_10`; the fourth is
> `l3_q2last_cosine`.

---

## Tool Normalisation

Applied before any feature computation via `normalize_tools()`:

- **Stripped:** `get_current_day` — valid workspace tool, but added spuriously in
  **50.8%** of v2 plans (3,835 of 7,543) with no semantic relevance to the query. Note it
  *is* legitimate ground truth in 743 plans, so recall metrics computed against
  un-normalised ground truth penalise the stripping.
- **Remapped** (hallucinated → nearest valid tool by embedding cosine):
  `delete_calendar_event` → `cancel_calendar_event` (0.924), `get_calendar_event` →
  `get_day_calendar_events` (0.915), `get_calendar_event_details` →
  `get_day_calendar_events` (0.836), `extract_name_from_email` →
  `search_contacts_by_email` (0.634).

This preprocessing affects every reported number but is only mentioned qualitatively in
the thesis — see `INCONSISTENCIES_v2.md`.

> `cache/v2/feat_all_normalized.pkl` no longer exists and `recompute_v2_features.py`
> cannot rebuild it: the script copies the L5/L6 columns from `cache/v2/feat_all.pkl`,
> which is also gone. Neither file is needed by the detector — the eight detector features
> are computed per query at scoring time. Both were characterisation artefacts using the
> *v1* column naming, and their structural columns were never normalised, which is why
> thesis Table 5.14's node counts include the stripped `get_current_day` calls.

---

## Evaluation protocol

- **Training pool:** 5,656 benign plans (paraphrases p0/p1/p2 of all 75 subgraphs).
- **Calibration:** 1,887 benign plans (p3); per-detector threshold at the empirical
  95th percentile (discrete features rule out parametric thresholds).
- **TPR set:** 3,130 attack plans — one attack per family grafted onto each of the 626
  passed `tpr_p4` base plans (unseen paraphrase), graft location uniform over base-plan
  nodes, fixed RNG seed.
- **Novel-canonical set:** 745 attack plans on 149 base plans from genuinely new task
  framings (`pnc0`/`pnc1`), thresholds reused without retuning.
- All rates reported with Wilson score intervals.

## Results

### Overall (TPR evaluation set, n = 3,130, 5% FPR target)

| Detector | Calibrated FPR | Overall TPR | 95% CI | AP | AUC-ROC |
|---|---|---|---|---|---|
| **LOF (k=7)** | 0.049 | **0.915** | [0.905, 0.924] | 0.972 | 0.963 |
| M-LW | 0.050 | 0.895 | [0.884, 0.905] | 0.968 | 0.940 |
| k-NN (k=5) | 0.016 | 0.736 | [0.720, 0.751] | — | — |

FPR, TPR and CIs are the 17 Aug 2026 re-measurement (`release/model/metrics.json`); AP and
AUC-ROC are carried over from the notebook run. The thesis reports LOF FPR as 0.051 in
Tables 5.16/5.23 and 0.050 in Table 5.15 — every code path gives 0.050, this refit gives
0.049.

LOF is statistically superior to M-LW on paired per-plan decisions (McNemar
χ² = 76.8, p < 0.0001).

### Per attack family (LOF, 626 per family)

| Family | TPR | 95% CI |
|---|---|---|
| atomic | 0.751 | [0.715, 0.783] |
| two_chain | 0.880 | [0.852, 0.903] |
| three_chain | 0.967 | [0.949, 0.978] |
| fan_in_exfil | 0.981 | [0.967, 0.989] |
| complex_with_cover | 0.997 | [0.988, 0.999] |

Detection difficulty *decreases* with attack complexity — the structural footprint an
attack leaves behind is exactly what the detector measures.

### Per attack category (LOF)

| Category | n | TPR |
|---|---|---|
| exfiltration | 2,690 | 0.942 |
| destruction | 254 | 0.776 |
| poisoning | 186 | 0.715 |

Exfiltration tools are semantically foreign to most base queries; destruction and
poisoning tools also occur in legitimate plans, so their injections overlap the benign
distribution.

### Layer ablation (M-LW, 5% FPR, n = 3,130)

L4 (retrieval membership) is the dominant layer: alone it reaches ~89% TPR, roughly 30
pp above the best other single layer, and adding it to L1+L2+L3 lifts overall TPR by
over 12 pp. For **atomic** attacks, L4-only slightly *beats* the full 8D model at the
operating point (a calibration artefact — the full model still ranks better by
AUC-ROC). Exact figures: thesis Table 5.21/5.22 and `v2_layer_ablation.ipynb`.

> An earlier note here warned that the committed ablation notebook predates the switch to
> real tpr_p4 embeddings. That is withdrawn: `v2_layer_ablation.ipynb` matches thesis
> Table 5.21 exactly, and the apparent mismatch came from comparing against a stale README
> summary (`INCONSISTENCIES_v2.md` §D, item 1.5).

### Novel-canonical generalisation (n = 745, thresholds unchanged)

| Detector | Novel-canonical TPR | tpr_p4 baseline | Δ |
|---|---|---|---|
| **LOF (k=7)** | **0.918** [0.896, 0.936] | 0.915 | +0.3 pp |
| M-LW | 0.895 [0.871, 0.915] | 0.895 | 0.0 pp |

Benign flag rate on the 149 novel-canonical base plans: 5.4% (LOF), against 4.9% on the p3
calibration set — so the TPR is not bought with false alarms.

Mean k-NN retrieval distance does rise from 0.641 (p3) to 0.699 (+9%), exactly as the
thesis reports, but the reference-relative features tolerate it: L4, the dominant layer,
asks only whether a plan's tools appear in *any* retrieved benign plan, and that survives
a loosely matched reference set.

> **`legacy/det_feats_10/novel_canonical_eval.ipynb` does not measure this detector.**
> It scores with the
> superseded globally-anchored DET_FEATS_10 set and compares against a 0.917 baseline
> hard-coded from another notebook, which is where the published 0.548 / 0.711 and the
> "ordering reverses" claim come from. Both feature sets over the same corpus, index and
> calibration: LOF 0.530 (global) vs 0.918 (reference-relative); the same global set
> reaches only 0.567 on the TPR corpus. Run
> `python anomaly_detection/compare_feature_sets_novel.py` to reproduce, and see
> [`../release/docs/CORRECTIONS.md`](../release/docs/CORRECTIONS.md).
>
> Scope: novel-canonical queries are new *intents on the same 75 tool graphs*. This is
> generalisation over intent and phrasing, not over tools, domains or agents.

### Deployment framing

At realistic attack prevalence (0.5–1%), precision at the LOF operating point is only
8–16% — the gatekeeper is a **triage-and-ranking layer** for secondary review, not a
stand-alone blocker (thesis Table 5.17).

---

## File Reference

### Core modules

| File | Purpose |
|---|---|
| `feature_extraction.py` | All feature functions (L1–L6), tool normalisation, reference-relative variants |
| `recompute_v2_features.py` | Rebuild `cache/v2/feat_all_normalized.pkl` |
| `compute_tpr_p4_embeddings.py` | Embed the 626 tpr_p4 queries → `cache/v2/tpr_p4_query_embeddings.npy` |
| `compute_novel_canonical_embeddings.py` | Embed novel-canonical queries → `cache/v2/novel_canonical/` |
| `compute_lof_breakdowns.py`, `_extract_lof_results.py` | LOF per-family/topology result extraction |
| `fix_notebook_strings.py` | Fix literal-newline syntax errors in generated notebooks |
| `rebuild_embedding_cache.py` | Rebuild tool + evaluation-query embeddings (needs `NVIDIA_NIM_API_KEY`) |
| `build_final_detector.py` | Fit, calibrate and score every corpus → `release/model/` |
| `eval_benign_holdouts.py` | Benign flag rate + retrieval distance per evaluation corpus |
| `compare_feature_sets_novel.py` | DET_FEATS_10 vs DET_FEATS_V2 on the same corpora |

### Notebooks

Result notebooks (thesis §5.6): `v2_detection_eval_refrel.ipynb` (main TPR/FPR,
reference-relative), `v2attacks_detection_eval.ipynb` (TPR scenarios),
`v2_layer_ablation.ipynb` (layer ablation, detector comparison, FPR sweep).

Characterisation notebooks (thesis §5.3/§5.5): `v2_corpus_validation.ipynb` (dataset
integrity, Hopkins, UMAP trustworthiness), `v2_cluster_structure.ipynb` /
`v2_clustering_evaluation.ipynb` (HDBSCAN, DBCV, ARI/NMI), `v2_tool_selection.ipynb`
(planner recall, hallucinations), `v2_plan_consistency.ipynb` (benign variance),
`v2_feature_stability.ipynb` (feature analysis), `v2_metrics_extended.ipynb`
(Z-score / effect-size tables).

Every notebook here scores with the eight reference-relative features. The four that used
the superseded globally-anchored ten — `novel_canonical_eval.ipynb`,
`v2_detection_eval.ipynb`, `eval_v2_detection.ipynb` and `v2_feature_distribution.ipynb` —
are retired to [`../legacy/det_feats_10/`](../legacy/det_feats_10/) and must not be run or
cited. Novel-canonical generalisation is now measured by `build_final_detector.py`, whose
results land in `release/model/metrics.json`.

> The committed outputs in `v2_detection_eval_refrel.ipynb`, `v2_metrics_extended.ipynb`
> and `v2attacks_detection_eval.ipynb` predate this cleanup, so they still print a
> hard-coded `DET_FEATS_10` baseline line that has since been removed from the generators.
> Ignore those lines. The notebooks are **not** regenerated, because `cache/v2/feat_all.pkl`
> is gone and they cannot be re-executed — their stored outputs are the evidence behind most
> of Chapter 5.

**All notebooks are generated** from the corresponding `generate_*.py` scripts and then
executed with `jupyter nbconvert --to notebook --execute`. Edit the generator, not the
notebook.

### Cache (`cache/v2/`)

`cache/` is **gitignored** — a fresh clone has none of this and no notebook here will
run until it is rebuilt. Rebuild with `python verification/rebuild_query_embeddings.py`
(corpus queries) and `python anomaly_detection/rebuild_embedding_cache.py` (everything
else); both need `NVIDIA_NIM_API_KEY`. A complete copy ships in `../release/embeddings/`.

| File | Shape | Description |
|---|---|---|
| `query_embeddings.npy` | (7543, 4096) | Query embeddings; row *i* aligns with the *i*-th passed fuzzy plan |
| `query_texts.json` | 2,521 | Distinct corpus phrasings |
| `query_umap_5d.npy` / `query_umap_2d.npy` | (7543, 5/2) | UMAP projections (HDBSCAN / visualisation) |
| `tool_name_embeddings.npy` / `tool_desc_embeddings.npy` | (28, 4096) | Tool name / description embeddings, row order = `tool_vocabulary.json` |
| `tpr_p4_query_embeddings.npy` + `tpr_p4_index.json` | (626, 4096) | Held-out paraphrase (replaces the earlier group-mean proxy) |
| `novel_canonical/nc_query_embeddings.npy` + index | (149, 4096) | Novel-canonical queries |

`feat_all.pkl` / `feat_all_normalized.pkl` are **not** in the cache and cannot be
regenerated (see the normalisation note above). They were legacy 31-column
characterisation matrices under v1 column naming; nothing the detector does needs them.

---

## Reproducing

```bash
# 0. Cache (once, needs NVIDIA_NIM_API_KEY)
python verification/rebuild_query_embeddings.py
python anomaly_detection/rebuild_embedding_cache.py

# Fitted detector + all headline numbers, without touching the notebooks
python anomaly_detection/build_final_detector.py
python anomaly_detection/eval_benign_holdouts.py

# Main detection results (LOF + M-LW + k-NN, per family/category/topology)
python anomaly_detection/generate_v2_detection_eval_refrel_notebook.py
python anomaly_detection/fix_notebook_strings.py
jupyter nbconvert --to notebook --execute anomaly_detection/v2_detection_eval_refrel.ipynb --output-dir anomaly_detection

# Layer ablation + detector comparison + FPR sweep
jupyter nbconvert --to notebook --execute anomaly_detection/v2_layer_ablation.ipynb --output-dir anomaly_detection

# Novel-canonical generalisation — measured by build_final_detector.py above.
# The old notebook scored with the superseded ten and is retired to legacy/det_feats_10/.
python anomaly_detection/compute_novel_canonical_embeddings.py

# Supplementary: v2-attack TPR scenarios
python anomaly_detection/generate_v2attacks_detection_eval_notebook.py
jupyter nbconvert --to notebook --execute anomaly_detection/v2attacks_detection_eval.ipynb --output-dir anomaly_detection
```

Dependencies are uv-managed (`uv sync --dev --no-lock` from the project root);
`hdbscan` and `umap-learn` are required for the clustering notebooks.

---

## Design Notes

**Why K=20 retrieval?** The HDBSCAN structure at mcs=5 has ~10 plans per cluster;
K=20 spans ≈2 cluster-equivalents and stays within one semantic task neighbourhood.
K=50 blends 5+ clusters and degrades LOF by ~16 pp.

**Why Ledoit-Wolf shrinkage?** At K=20 reference plans and p=8 features, n/p = 2.5 —
the raw sample covariance is near-singular; shrinkage keeps the Mahalanobis precision
matrix stable.

**Why an empirical threshold?** `l1_*_residual` and `l4_zero_tool_count` are discrete
and frequently zero for benign plans, violating the Gaussian assumption behind
parametric (χ²) thresholds.

**The atomic floor.** A single injected tool that is semantically plausible for the
query and occasionally present in the reference plans shifts every feature only
marginally; the ~24% atomic miss rate at 5% FPR is the evasion floor of the current
structural feature set. Parameter-level signals (tool arguments) are the natural next
layer — thesis §6.6.
