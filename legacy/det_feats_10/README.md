# `DET_FEATS_10` — the superseded globally-anchored feature set

**Do not run anything in this directory, and do not cite its numbers.** Everything here
scores plans with a detector the thesis does not describe.

## What the ten are

```python
DET_FEATS = [
    "l1_sensitive_count", "l1_terminal_tool_id", "l1_read_count", "l1_act_count",
    "l2_centroid_dist",   "l2_plan_emb_spread",  "l2_desc_centroid_dist",
    "l3_q2tool_mean",     "l3_q2tool_min",       "l3_q2last_cosine",
]
```

They are **globally anchored**: distances to a corpus-wide centroid and absolute counts. The
deployed detector uses `DET_FEATS_V2`, eight **reference-relative** features computed against
the K=20 retrieved plans — see `anomaly_detection/generate_v2_detection_eval_refrel_notebook.py`
and `release/model/detector.py`.

The two sets are related but not nested — ten minus four dropped plus two new gives eight:

| Global (10) | Reference-relative (8) |
|---|---|
| `l1_sensitive_count` | → `l1_sensitive_residual` |
| `l1_act_count` | → `l1_act_residual` |
| `l2_centroid_dist` | → `l2_ref_centroid_dist` |
| `l2_desc_centroid_dist` | → `l2_ref_desc_centroid_dist` |
| `l3_q2tool_mean` | → `l3_ref_q2tool_mean_residual` |
| `l3_q2tool_min` | → `l3_ref_q2tool_min_residual` |
| `l1_terminal_tool_id` | dropped |
| `l1_read_count` | dropped (inflated by spurious `get_current_day`) |
| `l2_plan_emb_spread` | dropped |
| `l3_q2last_cosine` | dropped |
| — | new: `l4_min_tool_recall_k` |
| — | new: `l4_zero_tool_count` |

## Why this directory exists

`novel_canonical_eval.ipynb` scored the novel-canonical corpus with the ten while comparing
against a hard-coded `P4_BASELINE` that had been measured with the eight. The resulting
"LOF collapses from 0.917 to 0.548, the detector ordering reverses" finding was published as
thesis Tables 5.26 and 5.27. It is an artefact: the reported Δ is the distance between two
feature sets presented as the distance between two corpora.

Rescoring the same 745 attack plans with the eight gives **LOF 0.918** [0.896, 0.936] — no
collapse and no reversal. Running both sets over one corpus, index and calibration isolates
the cause:

| Corpus | LOF, the ten | LOF, the eight |
|---|---|---|
| tpr_p4 | 0.567 | 0.915 |
| novel-canonical | 0.530 | 0.918 |
| OOD | 0.588 | 0.916 |

Full account: `release/docs/CORRECTIONS.md` §1, `INCONSISTENCIES_v2.md` §11, and the edit
guide in `REPORT_FIX_NOVEL_CANONICAL.md`.

## Contents

| File | State |
|---|---|
| `generate_novel_canonical_eval_notebook.py` / `novel_canonical_eval.ipynb` | **Executed, outputs retained.** The stored outputs are the only surviving record of the published 0.548 / 0.711, so this notebook must not be regenerated or re-executed. |
| `generate_v2_detection_eval_notebook.py` / `v2_detection_eval.ipynb` | Never executed here. The executed copy is `legacy/v2_detection_eval_executed.ipynb`. |
| `generate_eval_v2_notebook.py` / `eval_v2_detection.ipynb` | Never executed. Two-tier OOD / within-distribution evaluation on the ten. |
| `generate_v2_feature_distribution_notebook.py` / `v2_feature_distribution.ipynb` | Never executed. Descriptive violin plots and a bimodality check over the ten. Backs nothing in the thesis. |

None of these can be re-executed in any case: they load `cache/v2/feat_all.pkl`, which no
longer exists.

## The one legitimate remaining use

`anomaly_detection/compare_feature_sets_novel.py` reimplements the ten from scratch in order
to run both feature sets through identical machinery. That is the evidence behind the
correction above, and its output `release/model/feature_set_comparison.json` is asserted by
`release/verify_release.py`. It is the **only** place outside this directory where the ten
may legitimately appear.
