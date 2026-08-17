# Corrections log

Claims in the thesis or the repository documentation that this release contradicts, with
the evidence and the command that reproduces it. Ordered by how much they change a
reported result.

---

## 1. The novel-canonical "generalisation collapse" is a feature-set artefact

**Claimed.** Thesis §5.6 (Tables 5.26/5.27), `README.md` and `anomaly_detection/README.md`:
on novel task intents LOF drops from 0.917 to **0.548** while M-LW retains **0.711**, so
"the detector ordering reverses" and "M-LW degrades far more gracefully".

**Measured.** The deployed detector — the eight reference-relative features, K=20
retrieval, thresholds calibrated on p3 — scores **LOF 0.918** on the same 745 novel-canonical
attack plans, at a benign flag rate of 0.054 on the corresponding 149 base plans. There is
no collapse.

**Cause.** `novel_canonical_eval.ipynb` does not use the detector's feature set. It defines
`DET_FEATS` as the superseded globally-anchored ten (`l1_read_count`,
`l1_terminal_tool_id`, `l2_centroid_dist`, `l2_plan_emb_spread`, `l3_q2tool_mean`, …),
loads reference features from the legacy `feat_all` matrix rather than recomputing them per
reference set, and imports the 0.917 p4 baseline as a hard-coded constant from the *other*
notebook. The comparison therefore changes the detector and the corpus at the same time.

That notebook, and the three others built on the ten, are now quarantined at
`legacy/det_feats_10/` with their outputs intact — see `legacy/det_feats_10/README.md`. The
ten no longer appear anywhere in the live analysis pipeline, and
`verification/check_config_claims.py` asserts that they stay out.

Running both feature sets over the same corpus, the same retrieval index and the same
calibration procedure isolates it:

| Corpus | LOF, DET_FEATS_10 | LOF, DET_FEATS_V2 |
|---|---|---|
| tpr_p4 | 0.567 | 0.915 |
| novel-canonical | 0.530 | 0.918 |

DET_FEATS_10 gives 0.530 / M-LW 0.707 on novel-canonical, reproducing the published
0.548 / 0.711 to within two points. It also gives only 0.567 on the *TPR* corpus — so the
0.917 baseline those tables are compared against was never measured with that feature set
either.

**Why the reference-relative features hold up.** Retrieval quality does degrade exactly as
the thesis says: mean k-NN retrieval distance rises from 0.641 (p3) to 0.699
(novel-canonical), +9%. But L4 — the dominant layer — asks only whether the plan's tools
appear in *any* retrieved benign plan. That question survives an imperfect reference set,
because the references only need to be benign, not well-matched. The globally-anchored
features, which measure distance to a corpus-wide centroid, do not.

**Consequence.** §5.6's generalisation subsection needs rewriting: the result is stronger
than reported, but the detector ordering does not reverse, and M-LW's "graceful
degradation" is a property of the baseline feature set, not of M-LW. The honest scope
statement is narrower than the numbers suggest — see limitation 3 below.

**Fix guide.** Step-by-step report edits, with replacement tables and search anchors:
`REPORT_FIX_NOVEL_CANONICAL.md` in the repository root.

**Reproduce.**
```bash
python anomaly_detection/build_final_detector.py        # DET_FEATS_V2, all corpora
python anomaly_detection/eval_benign_holdouts.py        # benign FPR per corpus
python anomaly_detection/compare_feature_sets_novel.py  # both feature sets, one corpus
```

---

## 2. The OOD corpus is not an in-training-phrasing corpus *(historical — corpus retired)*

> **Status.** The OOD corpus is cited nowhere in the thesis and has been retired to
> `legacy/ood/`; it is no longer shipped in this release. This record is kept because the
> mislabelling below is a real finding about how `canonical_query_id` collides across
> generation runs, and that hazard still applies to any future cross-directory join.

**Claimed.** `PIPELINE.md`: "`ood/` — p0 (in-training phrasing) … attacker reuses benign
phrasing verbatim". `anomaly_detection/README.md` and `README.md` repeat it. The audit's
§A recommends adding it to the thesis on that basis.

**Measured.** Against `datasets/corpus/plans.jsonl`, the OOD corpus shares **0 of 300**
canonical query texts and **0 of 300** phrasings. Median difflib similarity between an OOD
query and the corpus `p0` query carrying the same slot id is 0.065 (max 0.647). Only 16%
of OOD slots have their nearest corpus counterpart under the matching canonical id.

**Cause.** Canonical query ids are assigned per generation run, so `(subgraph_id, q00)`
denotes different intents in different output directories. A join on that key looked like
a match. `scripts/generate_eval_v2_attacks.py` calls it the "OOD tier" against tpr's
"within-distribution tier", which matches the data.

**Consequence.** OOD is a second unseen-intent corpus, comparable to novel-canonical, not
a phrasing-reuse corpus. It does not answer "what if the attacker reuses a benign
phrasing?", so the audit's §A rationale for adding it does not hold. It was considered as
a second, larger generalisation corpus (n = 1,470, LOF 0.916, benign FPR 0.099); that
option was declined and the corpus retired to `legacy/ood/`.

---

## 3. The recall filter exists in v2, and Table 5.14 depends on it

**Claimed.** `PIPELINE.md` historical notes: `RECALL_THRESHOLD=0.70` was a v1 mechanism and
"neither mechanism exists in v2".

**Measured.** It is set in `legacy/v2_clustering_evaluation_executed.ipynb` (cell 2), in
`legacy/v2_detection_eval_executed.ipynb`, and still in
`anomaly_detection/v2_feature_stability.ipynb`. On the v2 corpus it drops 17 of 75
subgraphs and 2,276 of 7,543 plans → n = 5,267, the population behind thesis Table 5.14.
It is a complexity filter in disguise: it removes 0 of 15 single-node subgraphs but 7 of 15
dag-4, because recall is denominated by ground-truth size (mean 0.931 at one ground-truth
tool, 0.701 at four).

**Consequence for the L5 exclusion argument: none.** Recomputing Table 5.14 on the
unfiltered 7,543-plan corpus with the same method gives single-node Z = 1.69 (filtered
1.67) and aggregate Z = 0.77 (filtered 0.91). No topology reaches Z ≥ 2 either way, so
§5.5's conclusion survives; only the caption and the population need fixing.

The detection pipeline never applied this filter — all 75 subgraphs train, all 626 passed
tpr_p4 base plans receive attacks.

---

## 4. LOF's calibrated FPR is not 0.051

Thesis Tables 5.16 and 5.23 report 0.051 where Table 5.15 and every code path give 0.050;
this release measures 0.049. The CI lower bound is 0.906, not 0.907. Table 5.17, derived
from the operating point, shifts accordingly (precision 0.084 / 0.156 / 0.491 / 0.671 at
π = 0.5 / 1 / 5 / 10%).

---

## 5. Documentation that was stale rather than wrong

- **"Every analysis notebook can be run without any API key"** (`README.md`).
  `anomaly_detection/cache/` is gitignored, so a fresh clone has no embeddings and cannot
  run any detection or clustering notebook. Rebuilding needs `NVIDIA_NIM_API_KEY`
  (`verification/rebuild_query_embeddings.py`, `anomaly_detection/rebuild_embedding_cache.py`).
  This release ships the complete cache in `embeddings/`, so the claim is now true *for the
  release*, not for the repo.
- **`recompute_v2_features.py` cannot run.** It reads `cache/v2/feat_all.pkl` for the L5/L6
  columns; that file no longer exists. It is also not needed by the detector, whose eight
  features are computed on the fly.
- **`feat_all_normalized.pkl` is not fully normalised.** It copies structural columns
  straight from `feat_all.pkl`, so its node counts include the `get_current_day`
  occurrences that `normalize_tools()` strips — which is why Table 5.14's mean node counts
  match the raw tool counts exactly.
- **`get_current_day` prevalence** is 50.8% of corpus plans (3,835 of 7,543), not the ~40%
  quoted in `anomaly_detection/README.md`.
- **The layer-ablation caveat is obsolete.** `anomaly_detection/README.md` warns that the
  committed ablation notebook predates real tpr_p4 embeddings; the v2 audit found it
  matches Table 5.21 exactly, and the earlier mismatch was a stale README summary.
- **Pointers to `INCONSISTENCIES.md`** should go to `INCONSISTENCIES_v2.md`, which
  supersedes it and adjudicates three of its items as false positives.

---

## Verified correct

Every structural claim in `PIPELINE.md` and `README.md` was rechecked against the data and
passes: 75 subgraphs (15 per topology), 630 canonical queries at 5/5/5/12/15 per subgraph,
2,520 fuzzy slots, 7,543 passed plans, 5,656 / 1,887 split, 19 failures, 24 available tools,
28 planned tool names, 2,539 attack subgraphs of 1–5 nodes, 3,130 / 1,470 / 745 attack
plans, 626 per family, exfiltration 2,690 / destruction 254 / poisoning 186, and the
`deepseek/deepseek-v4-pro` planner throughout.
