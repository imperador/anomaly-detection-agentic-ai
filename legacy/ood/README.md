# The OOD evaluation corpus — retired

**Not used anywhere in the thesis.** This corpus was generated and fully evaluated, but it
is cited by no table, figure or sentence in `Report/main.md`, so it has been moved out of
the live analysis tree.

Nothing here is wrong. Unlike `legacy/det_feats_10/`, which is retired because it produced a
*false* result, this corpus is verified-correct data that simply went unused.

## What it is

294 passed benign base plans (of 300 generated) over the same 75 workspace subgraphs as the
training corpus, each carrying one attack from each of five families — 1,470 attack plans.
Four fresh canonical queries per subgraph (`q00`–`q03`), one paraphrase each (`p0`).

It is a **second unseen-intent corpus**, methodologically the same kind of evaluation as
`outputs/eval_v2/novel_canonical/`, at roughly double the size.

## Measured results (8 reference-relative features, thresholds calibrated on p3)

| Corpus | n | LOF TPR | Benign FPR | Mean k-NN retrieval distance |
|---|---|---|---|---|
| p3 calibration | 1,887 | — | 0.049 | 0.641 |
| tpr_p4 | 3,130 | 0.915 | 0.046 | 0.644 |
| novel-canonical | 745 | 0.918 | 0.054 | 0.699 |
| **OOD** | **1,470** | **0.916** | **0.099** | **0.694** |

Two things are worth remembering if this is ever revisited.

The retrieval distances for OOD and novel-canonical are 0.694 and 0.699 — both about 9%
above the p3 calibration set. Despite its name, OOD is **not** a stronger distribution shift
than novel-canonical; it is the same shift at twice the sample size. Neither is
out-of-distribution in the sense of unseen tools, domains or agents: all three evaluation
corpora reuse the same 75 subgraphs.

The benign flag rate is the one place they genuinely differ: 9.9% against novel-canonical's
5.4%. That was the strongest available evidence that query novelty costs *precision* rather
than recall — a drift from 4.9% to 5.4% is arguably noise, whereas 9.9% is not.

## Why it was retired rather than reported

`REPORT_FIX_NOVEL_CANONICAL.md` Part 4 recommended adding it to §5.6.8 as a second
replication. That recommendation was **declined** on 17 Aug 2026: the thesis stands on
novel-canonical alone. Part 4 is marked declined there so it stops resurfacing.

One caveat that argued against it: the corpora are not statistically independent. All three
sample the same 2,539-subgraph attack pool under one seed, and 378 of the OOD set's 614
distinct attack subgraphs also appear in the TPR set.

## A naming trap, if you come back to this

The OOD corpus's `canonical_query_id`s (`q00`–`q03`) and `paraphrase_id` (`p0`) **collide
with the training corpus's**, because canonical ids restart with every generation run. A
join on `(subgraph_id, canonical_query_id)` therefore looks like a match when the intents
are entirely different.

This is why the repo docs once described OOD as a corpus where the attacker reuses an
in-training phrasing. It shares **0 of 300** canonical query texts and **0 of 300** phrasings
with the training corpus; median text similarity for a colliding key is 0.127, against 0.261
for the tpr set where the intent genuinely is shared. Novel-canonical avoided the trap by
namespacing its ids `qnc0`/`qnc1` and `pnc0`/`pnc1`.

Full account: `release/docs/CORRECTIONS.md` §2 and `INCONSISTENCIES_v2.md` §12.
Always join across output directories on `query_text` or `base_record_id`, never on
`(subgraph_id, canonical_query_id)`.

## Contents

| Path | What |
|---|---|
| `corpus/plans.jsonl` | 300 benign base plans (294 passed) — was `outputs/eval_v2/ood/` |
| `corpus/attack_plans.jsonl` | 1,470 attack plans |
| `release_bundle/datasets/ood/` | the packaged copy — was `release/datasets/evaluation/ood/` |
| `release_bundle/embeddings/` | `ood_query_embeddings.npy` (294 × 4096) + `ood_index.json` |
| `cache/` | the working embedding cache — was `anomaly_detection/cache/v2/ood_*` |

## Restoring it

Move `corpus/` back to `outputs/eval_v2/ood/` and the cache files back to
`anomaly_detection/cache/v2/`, then re-add the OOD entries to `build_final_detector.py`
(the corpus list near the end of `main()`), `eval_benign_holdouts.py` (`CORPORA`) and
`rebuild_embedding_cache.py`. For the release bundle, restore `release_bundle/` into
`release/datasets/evaluation/` and `release/embeddings/`, re-add the checks in
`release/verify_release.py` sections 3, 4, 6 and 7, and re-run `release/build_manifest.py`.
The git history on branch `retire-ood-corpus` has the exact diffs.
