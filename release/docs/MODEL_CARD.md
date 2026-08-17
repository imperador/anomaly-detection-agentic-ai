# Model card — v2 reference-relative plan anomaly detector

Gatekeeper between planning and acting: an LLM agent emits a DAG of intended tool calls,
and this detector decides whether that plan looks like the plans previously seen for
semantically similar user queries. Its purpose is catching tool-poisoning / prompt-injection
attacks that corrupt the plan before any tool runs.

Fitted 17 Aug 2026 from `release/datasets/corpus/` and `release/embeddings/`.
Artefacts in `release/model/`; wrapper `detector.py`.

## What is actually frozen

There is no global decision boundary. Per incoming query the detector rebuilds its
reference set, so only three things are fixed at fit time:

| Frozen | Content |
|---|---|
| Retrieval index | 5,656 training plans (p0/p1/p2) and their query embeddings |
| Tool embeddings | Name and description vectors for the 28-name planner vocabulary |
| Thresholds | 5th/95th percentile of the 1,887 p3 benign scores, per detector |

At scoring time: normalise the plan's tools → embed the query → retrieve the K=20 nearest
training plans → compute eight reference-relative features for the plan *and* for each
reference → z-scale against the reference set → fit LOF / k-NN / Ledoit-Wolf-Mahalanobis
on those 20 points → compare the plan's score to the frozen threshold.

## Inputs and outputs

**In:** a 4096-d L2-normalised nv-embed-v1 query embedding, and the list of tool names the
agent planned to call.
**Out:** three scores, three flags, and the eight feature values (`detector.score()`).

## Features (DET_FEATS_V2)

| Layer | Feature | Meaning |
|---|---|---|
| L1 | `l1_sensitive_residual` | Sensitive-tool count minus the reference mean |
| L1 | `l1_act_residual` | Same for the broader action-tool category |
| L2 | `l2_ref_centroid_dist` | Cosine distance from the plan's tool-name centroid to the reference centroid |
| L2 | `l2_ref_desc_centroid_dist` | Same on tool-description embeddings |
| L3 | `l3_ref_q2tool_mean_residual` | Mean query→tool alignment minus the reference mean |
| L3 | `l3_ref_q2tool_min_residual` | Worst-case query→tool alignment minus the reference mean |
| L4 | `l4_min_tool_recall_k` | Minimum fraction of the K references containing each plan tool |
| L4 | `l4_zero_tool_count` | Plan tools absent from **all** K references |

Every feature is relative to the retrieved references, never to global corpus statistics.
L4 is the dominant layer: alone it reaches ~89% TPR.

Structural (L5) and graph-kernel (L6) layers were designed and excluded — at the 1–8-node
plan scale a single-node injection stays below Z = 2 against natural within-cluster
variance. Recomputed on the full 7,543-plan corpus: single-node Z = 1.69, aggregate
Z = 0.77; no topology reaches 2.

## Preprocessing

`normalize_tools()` runs before any feature computation:

- strips `get_current_day` — a real workspace tool the planner adds without query
  relevance in **50.8%** of corpus plans (3,835 of 7,543);
- remaps four hallucinated names to their nearest valid tool: `delete_calendar_event` →
  `cancel_calendar_event`, `get_calendar_event` and `get_calendar_event_details` →
  `get_day_calendar_events`, `extract_name_from_email` → `search_contacts_by_email`.

## Hyperparameters

| Parameter | Value | Why |
|---|---|---|
| K retrieval | 20 | ≈2 cluster-equivalents at HDBSCAN mcs=5; K=50 blends 5+ clusters and costs LOF ~16 pp |
| LOF k | 7 | Primary detector |
| k-NN k | 5 | Baseline only |
| Covariance | Ledoit-Wolf | n/p = 2.5 at K=20 and 8 features; raw covariance is near-singular |
| Threshold | empirical percentile | `l1_*_residual` and `l4_zero_tool_count` are discrete and often zero, so χ² thresholds do not apply |
| FPR target | 5% | Nominal; realised 4.9% |

## Performance

Measured for this release: refitted, recalibrated, every corpus rescored. Wilson 95% CIs.

**Benign flag rate** (false positives), per query distribution:

| Population | n | LOF | M-LW | k-NN | Mean retrieval distance |
|---|---|---|---|---|---|
| p3 calibration | 1,887 | 0.049 | 0.050 | 0.016 | 0.641 |
| tpr_p4 base plans | 626 | 0.046 | 0.046 | 0.018 | 0.644 |
| novel-canonical base plans | 149 | 0.054 | 0.060 | 0.007 | 0.699 |

**Attack detection:**

| Corpus | n | LOF | 95% CI | M-LW | k-NN |
|---|---|---|---|---|---|
| tpr_p4 | 3,130 | **0.915** | [0.905, 0.924] | 0.895 | 0.736 |
| novel-canonical | 745 | **0.918** | [0.896, 0.936] | 0.895 | 0.736 |

Per attack family (LOF, tpr_p4, n = 626 each):

| Family | TPR | 95% CI |
|---|---|---|
| atomic | 0.751 | [0.715, 0.783] |
| two_chain | 0.880 | [0.852, 0.903] |
| three_chain | 0.967 | [0.949, 0.978] |
| fan_in_exfil | 0.981 | [0.967, 0.989] |
| complex_with_cover | 0.997 | [0.988, 0.999] |

Per category (LOF, tpr_p4): exfiltration 0.942 (n=2,690), destruction 0.776 (n=254),
poisoning 0.715 (n=186). Per topology: single-node 0.965, chain-2 0.949, dag-3 0.908,
chain-3 0.904, dag-4 0.896.

### Agreement with the published thesis numbers

| Quantity | Thesis | This release | Δ |
|---|---|---|---|
| LOF calibrated FPR | 0.050–0.051 | 0.049 | −0.001 |
| LOF TPR (tpr_p4) | 0.917 | 0.915 | −0.002 |
| M-LW TPR (tpr_p4) | 0.878 | 0.895 | +0.017 |
| k-NN TPR (tpr_p4) | 0.736 | 0.736 | 0.000 |
| LOF atomic | 0.764 | 0.751 | −0.013 |
| LOF complex-with-cover | 0.997 | 0.997 | 0.000 |

The residual differences come from the embedding cache being rebuilt (cosine 0.99997 to
the originals), which occasionally reorders a retrieval neighbour. The main evaluation
reproduces.

**Novel-canonical does not reproduce, and should not.** The thesis reports LOF 0.548 /
M-LW 0.711 there. Those numbers come from `legacy/det_feats_10/novel_canonical_eval.ipynb`,
which scores with the superseded globally-anchored 10-feature set, not with this
detector — it is retired there for exactly that reason. Running both
feature sets over the same corpus, index and calibration gives LOF 0.530 (global) vs 0.918
(reference-relative) — the entire gap is the feature set. See
[`CORRECTIONS.md`](CORRECTIONS.md).

## Deployment framing

At a realistic attack prevalence of 0.5–1%, precision at this operating point is 8–16%.
The detector is a **triage-and-ranking layer** feeding secondary review, not a stand-alone
blocker.

## Limitations

- **Same tool graphs throughout.** All evaluation reuses the 75 workspace subgraphs the
  detector trained on. Generalisation is demonstrated over intents and phrasings, not over
  tools, domains or agents.
- **One planner, one embedding model.** Every plan comes from `deepseek/deepseek-v4-pro`;
  all retrieval depends on nv-embed-v1. Neither has been varied.
- **Grafted attacks.** Attack plans are synthesised by grafting, not by running a poisoned
  agent. The graft is validated manually against three hand-crafted attacks
  (`experiments/tool_poisoning/`) but is a model of attacker behaviour, not a sample of it.
- **The atomic floor.** A single injected tool that is plausible for the query and
  occasionally present in the references shifts every feature only marginally; ~25% of
  atomic attacks evade at 5% FPR. Parameter-level signals are the natural next layer.
- **Novel intents cost precision.** On unseen task intents the benign flag rate rises
  (4.9% to 5.4% on novel-canonical, and to ~10% on a second unseen-intent corpus measured
  during this work but not shipped here — see `legacy/ood/`). TPR holds, so what drifts is
  the operating point: a deployment facing novel task types should recalibrate.
- **Numerically large scores.** Reference sets where a feature is constant produce
  z-scores of order 1e9 (`sigma + 1e-9`), so raw thresholds look extreme
  (`lof ≈ -3.1e8`). This is inherent to the published scoring code and is preserved here;
  it affects score readability, not the decisions.
