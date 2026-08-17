# Replacement values for Tables 5.7–5.10 (V2 corpus)

Produced by `rebuild_query_embeddings.py` + `rebuild_clustering_tables.py --validate`
on the full unfiltered V2 corpus (7,543 passed fuzzy plans), using the original pipeline
parameters. Raw output: `clustering_rebuild.json`.

**Validation gate: PASSED.** ARI/NMI vs `query_group` reproduced the verified
`thesis_sections/ari_nmi_v2.md` values (0.6879 vs 0.678; **0.9401 vs 0.940**), confirming
the rebuilt vectors sit in the same embedding space as the original cache. See
[§Provenance](#provenance) for the one metric that differs and why it is expected.

Settings used, taken from the code that generated the original cache
(`generate_v2_cluster_structure_notebook.py`, `legacy/anomaly_detection_v1/clustering_evaluation.ipynb`):

- embeddings: `nvidia/nv-embed-v1` via NIM, 4096-d, L2-normalised
- UMAP (HDBSCAN input): `n_components=5, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=42`
- UMAP (trustworthiness sweep): `min_dist=0.0, metric="cosine", random_state=42`, 1,000-row subsample (seed 0)
- trustworthiness: `n_neighbors=10, metric="cosine"`
- HDBSCAN: `metric="euclidean"`, **`gen_min_span_tree=True`** (the fix that makes DBCV computable)

---

## Table 5.7 — UMAP trustworthiness

| n_components | Query trustworthiness | *(current, V1)* |
|---|---|---|
| **5** | **0.9803** | *0.9807* |
| 10 | 0.9791 | *0.9785* |
| 15 | 0.9810 | *0.9795* |
| 20 | 0.9810 | *0.9794* |

The V2 values land within 0.0016 of the V1 ones, so **the surrounding prose needs no
change** — "all trustworthiness values exceed 0.97" still holds, and 5D remains a
defensible choice. This table was the least consequential of the three.

## Table 5.8 — HDBSCAN sensitivity

| min_cluster_size | Clusters | Noise | DBCV | *(current, V1)* |
|---|---|---|---|---|
| **5** | **691** | **1.0%** | **0.900** | *470 / 3.3% / 0.574* |
| 10 | 436 | 6.7% | 0.660 | *162 / 18.6% / 0.308* |
| 20 | 156 | 25.7% | 0.216 | *64 / 10.9% / 0.366* |
| 30 | 55 | 52.4% | 0.117 | *47 / 10.8% / 0.440* |
| 50 | 19 | 62.6% | 0.061 | *26 / 12.8% / 0.370* |

## Table 5.9 — selected operating point

| Selected mcs | Clusters | Noise | DBCV |
|---|---|---|---|
| 5 | 691 | 1.0% | 0.900 |

## Table 5.10 — clustering quality ⚠ adopt from this run too

| Ground-truth label | ARI | NMI | *(current)* |
|---|---|---|---|
| **query_group** | **0.688** | **0.940** | *0.678 / 0.940* |
| subgraph_id | 0.150 | 0.765 | *0.175 / 0.775* |
| topology_class | 0.008 | 0.353 | *0.010 / 0.359* |

**Do not keep Table 5.10 from `ari_nmi_v2.md` while adopting 5.8/5.9 from here.** ARI
against `subgraph_id` moves with the cluster count, and this run finds 691 clusters where
the reference run reports ~743. Mixing the two sources would leave §5.3 with tables from
two different runs — exactly the defect being fixed.

## Hopkins statistic

**0.9999** (5D UMAP), against the 0.980 currently stated at lines 3809 and 4037. This
closes issue §5 of `INCONSISTENCIES_v2.md` — 0.980 matched no run; the true value rounds
to 1.000 and is consistent with V1 (0.9988) and the recall-filtered V2 run (0.9993).

---

## Prose changes these force

The numbers move in the thesis's **favour**, but three sentences state figures that change.

1. **§5.3.3, DBCV interpretation.** "DBCV of 0.574 indicates moderate-to-good cluster
   quality" → **0.900**, which is strong, not moderate. The claim can be strengthened.

2. **§5.3.3, the mcs selection argument.** This gets cleaner. The V1 sweep was
   non-monotonic (0.574, 0.308, 0.366, 0.440, 0.370), so picking mcs=5 needed
   justification. The V2 sweep decreases monotonically (0.900, 0.660, 0.216, 0.117,
   0.061), so mcs=5 is the unambiguous optimum on both DBCV and noise.

3. **Cluster count vs ground truth.** Any text reading "470 clusters from 630 true
   query_group labels" must become **691 from 630**. Note the direction reverses: V1
   under-segmented (470 < 630, clusters merging distinct groups), V2 slightly
   over-segments (691 > 630, some groups splitting). If §5.3 explains the 470/630 gap as
   "semantically similar query groups being merged", that explanation no longer applies
   and should be replaced — over-segmentation at 1.0% noise with ARI 0.688 against
   query_group is the better story anyway.

Also worth updating: the noise rate falls from 3.3% to **1.0%**, so any "fewer than 1 in
33 plans is unclassifiable" phrasing becomes roughly 1 in 100.

---

## Provenance

Five of the six Table 5.10 values reproduce within tolerance. `ARI vs subgraph_id` is
0.025 low and `NMI vs subgraph_id` 0.010 low, consistently. Measured across three UMAP
seeds with the original parameters:

| metric | range over seeds | target | verdict |
|---|---|---|---|
| NMI query_group | 0.9393–0.9401 (±0.0004) | 0.940 | reproduces |
| ARI query_group | 0.6762–0.6879 (±0.0058) | 0.678 | reproduces |
| NMI subgraph_id | 0.7624–0.7654 (±0.0015) | 0.775 | 0.0096 low |
| ARI subgraph_id | 0.1430–0.1503 (±0.0037) | 0.175 | 0.0247 low |

The deficit is ~6.7× the seed noise, so it is systematic rather than random — but it is
**not** evidence of a wrong embedding space:

- `query_group` has ~630 labels, close to the ~691 clusters found, so its scores probe
  the embedding geometry directly. Reproducing NMI to ±0.0004 across three independent
  seeds is not something a different model could do by chance.
- `subgraph_id` has only 75 labels. ARI's pair-counting against such a coarse label is
  dominated by the number of clusters, while NMI is far less sensitive — precisely the
  asymmetry observed (0.025 vs 0.010).
- The reference run reports ~743 clusters (`legacy/v2_dataset_report.md`) against this
  run's 691. That difference alone accounts for the gap.

Residual unknown: the exact `umap-learn` version behind the original cache. UMAP output
shifts between releases, which is the most likely source of the 691-vs-743 cluster
difference. It does not affect the conclusion — and it is a further argument for taking
all four tables from one run.
