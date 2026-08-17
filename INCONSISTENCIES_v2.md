# Thesis ↔ Code Inconsistencies (v2) — findings and resolutions

Supersedes `INCONSISTENCIES.md`, which audited an older revision of the report
(`Report/main.html`) and contained three false positives. See §D for the adjudication
of every item in that document.

Evidence and method: [`verification/AUDIT.md`](verification/AUDIT.md). Re-run the checks
with `.venv/bin/python verification/audit.py`.

**Scope of this pass:** all 27 Chapter 5 tables, the Ch.3/4 tables feeding them, and the
numeric prose around them — 31 audited claims. 16 match exactly, 5 are corroborated
indirectly, 12 need action.

**Update, 17 Aug 2026.** The embedding cache was rebuilt (reproducing the originals to
cosine 0.99997), which made the deferred verification work runnable. §3's open question is
now closed — the Z < 2 claim survives on the unfiltered corpus — and two further issues
surfaced while re-measuring the detector end to end: §11 (novel-canonical) and §12 (OOD).
Everything is packaged in [`release/`](release/README.md).

---

## Summary

| # | Issue | Severity | Fix type |
|---|---|---|---|
| [1](#1-tables-57-59-report-v1-clustering-numbers) | Tables 5.7–5.9 report V1 clustering numbers | **High** | Needs re-run |
| [2](#2-corpus-levers-p-and-r-are-wrong-and-the-argument-behind-them-collapses) | Corpus levers P/R wrong; supporting argument collapses | **High** | Rewrite |
| [3](#3-table-514-is-computed-on-an-undocumented-filtered-population) | Table 5.14 uses an undocumented filtered population | **Medium** | Caption + check |
| [4](#4-lof-false-positive-rate-is-0050-not-0051--and-the-thesis-contradicts-itself) | LOF FPR 0.051 vs 0.050; internal contradiction | **Medium** | Text |
| [5](#5-hopkins-statistic-0980-matches-no-run) | Hopkins 0.980 matches no run | **Medium** | Text |
| [6](#6-eight-tool-names-do-not-exist) | 8 non-existent tool names in Ch.4 tables | Low | Text |
| [7](#7-l3-feature-names-are-missing-the-ref_-infix) | L3 feature names missing `ref_` infix | Low | Text |
| [8](#8-attack-subgraph-size-stated-as-1-4-nodes-actually-1-5) | Attack size "1 to 4 nodes" vs actual 1–5 | Low | Text |
| [9](#9-table-56-column-header-mislabels-plans-as-paraphrases) | Table 5.6 column header mislabelled | Low | Text |
| [10](#10-detector-name-drift-m-lw-vs-mhlw) | Detector name drift M-LW vs MH+LW | Low | Text |
| [11](#11-the-novel-canonical-results-were-produced-by-a-different-detector) | Novel-canonical results use the superseded feature set | **High** | Rewrite §5.6 |
| [12](#12-the-ood-corpus-is-mislabelled-in-the-repo-docs) | OOD corpus mislabelled as in-training phrasing | Medium | **Resolved** — corpus retired to `legacy/ood/` |

Issues 11 and 12 were added on 17 Aug 2026 while packaging `release/`; both are evidenced
in [`release/docs/CORRECTIONS.md`](release/docs/CORRECTIONS.md) and reproducible with the
scripts named there.

---

## 1. Tables 5.7–5.9 report V1 clustering numbers

**Severity: High.** `Report/main.md` lines 3831, 3863, 3891.

Section 5.3 describes clustering of the V2 corpus. Three of its four tables are verbatim
the **V1** run, copied from `legacy/anomaly_detection_v1/clustering_report.md`:

| Thesis | Copied from | V2 actually gives |
|---|---|---|
| 5.7 — trustworthiness 0.9807 / 0.9785 / 0.9795 / 0.9794 | V1 report lines 106–111 | 0.9853 (`legacy/v2_dataset_report.md` calls 0.9807 the *V1 baseline* explicitly) |
| 5.8 — 470/162/64/47/26 clusters, 3.3%/18.6%/10.9%/10.8%/12.8% noise, DBCV 0.574/0.308/0.366/0.440/0.370 | V1 report lines 132–138, all 15 cells | 459/273/91/40/23 clusters, 2.4%/8.7%/20.4%/25.1%/28.9% noise, **DBCV = nan** |
| 5.9 — mcs 5 → 470, 3.3%, 0.574 | V1 report line 153 | as above |

This matters beyond provenance. Per `CLAUDE.md`, the v1 corpus restricted the agent to
subgraph ground-truth tools and is *"invalid for FPR analysis"*; v2 exposes the full
workspace suite. V1 also covers ~5,042 plans, not 7,543.

**The DBCV column emits `nan` — but this is a one-line bug, not a limitation.** The V2
notebook constructs the clusterer as

```python
cl = hdbscan.HDBSCAN(min_cluster_size=mcs, metric="euclidean")
dbcv = float(cl.relative_validity_)   # raises AttributeError -> caught -> nan
```

`relative_validity_` is only populated when the estimator is built with
`gen_min_span_tree=True`. The V1 notebook
(`legacy/anomaly_detection_v1/clustering_evaluation.ipynb` cell 20) **does** pass that
flag; the V2 rewrite dropped it, so every DBCV silently became `nan`. Verified locally:
without the flag the attribute raises, with it the value computes normally.

Because V1 and V2 use the same implementation and the same attribute, a fixed V2 run
produces numbers **directly comparable** to the V1 0.574 currently in the table.

### Resolution

**Yes, this needs the query embeddings recomputed — but only those, and the job is
small.** See [`verification/RECOMPUTE_CLUSTERING.md`](verification/RECOMPUTE_CLUSTERING.md)
for the full procedure. In outline:

1. **Fix the DBCV bug first** — add `gen_min_span_tree=True` to the `hdbscan.HDBSCAN(...)`
   call in `anomaly_detection/v2_clustering_evaluation.ipynb` (cell 10) and its generator
   `generate_v2_clustering_evaluation_notebook.py`. One keyword argument.
2. **Regenerate `cache/v2/query_embeddings.npy`** — 2,521 unique query texts
   (≈211k tokens), not 7,543: each query is shared by its 3 planner runs. The original
   route was the NVIDIA NIM hosted API (`nvidia/nv-embed-v1` via an OpenAI-compatible
   endpoint), which needs an API key but no GPU.
3. **Derive UMAP 5D/2D** from those embeddings, then re-run the notebook. `umap-learn`,
   `hdbscan` and `scikit-learn` are already installed in `.venv`; these steps are
   CPU-only and take minutes.
4. Replace Tables 5.7, 5.8 and 5.9 with the V2 figures, and **commit the notebook with
   its outputs** — it currently has 13 code cells and 0 saved outputs, which is exactly
   why this went unnoticed.
5. Re-check the Hopkins value (§5) from the same run, since it comes from the same
   projection.

**If the embeddings genuinely cannot be regenerated**, the honest fallback is to relabel
Tables 5.7–5.9 as V1 baseline measurements and state that the V2 sweep was not re-run.
This weakens §5.3: the V2 numbers that *are* available (459 clusters, 2.4% noise on the
recall-filtered corpus) differ materially from the V1 ones reported, so the section would
be describing a corpus the thesis does not use.

⚠ Table 5.10 is **not** affected — it matches `thesis_sections/ari_nmi_v2.md` exactly and
is a genuine V2 result.

---

## 2. Corpus levers: P and R are wrong, and the argument behind them collapses

**Severity: High.** `Report/main.md` §5.2, lines 3699–3707.

The thesis states *"The repetitions R are set to 2 … The fuzzy phrasing for a canonical P
is set at 12 … the combination P×R yields 24 plans for each canonical query C."*

The pipeline does the opposite:

- `benign_query_generation/query_generation/config.py` → `n_fuzzed_per_canonical = 4`
- `outputs/run2/plans.jsonl` → `paraphrase_id ∈ {p0,p1,p2,p3}`, `run_index ∈ {0,1,2}`
- **628 of 630 canonicals carry exactly 12 plans** (one has 11, one has 15 — see §C.1)

So **P = 4, R = 3, 12 plans per canonical**. If P were 12 and R were 2 the corpus would
be ≈15,120 plans — double the ~7,500 the thesis itself reports.

**This is not a renumbering fix.** The justification is that 24 *"is just one shy of the
pooled stability threshold of the Dag-4 topology"*. I re-ran the pilot offline and
confirmed that threshold is **25** (Table 5.4 verifies exactly), so at the real figure of
12 the corpus sits at less than half of it. The sentence cannot survive a numeric
correction.

**There is also a three-way disagreement.** §5.1 concludes the dataset *"caps each
paraphrase at 2 runs … All remaining budget is directed toward generating more fuzzy
paraphrases"* — maximise P, minimise R. §5.2 claims P=12/R=2. The implementation is
P=4/R=3: few paraphrases, more runs each. Three different designs are described as one.

### Resolution

Replace the §5.2 passage. Suggested wording:

> The results of the pilot inform the following approach for determining the corpus size
> $N$. The fuzzy phrasing count $P$ is set to 4 to spread the budget across distinct
> phrasings, and the repetitions $R$ are set to 3 to capture the residual stochastic
> variation within each phrasing. The combination $P \times R$ yields 12 plans for each
> canonical query $C$. This exceeds the runs-only stability threshold for every topology
> (3, 3 and 11 for single-node, chain-2 and dag-4 respectively, Table 5.4), so the
> within-phrasing plan distribution is saturated. It does not reach the pooled stability
> threshold of 25 for dag-4; that threshold is instead approached at the level of the
> retrieval neighbourhood, since a $K=20$ reference set pools plans across neighbouring
> canonical queries rather than within a single one — and it is the neighbourhood, not
> the individual canonical query, that defines the reference distribution the detector
> scores against.

Then reconcile §5.1: either soften its "maximise paraphrases, cap runs at 2"
recommendation to match what was built, or add one sentence explaining the deviation
(generation cost and failure rate on fuzzy generation for the complex topologies is the
plausible reason — 19 generations failed, concentrated in chain-3/dag-3/dag-4).

---

## 3. Table 5.14 is computed on an undocumented filtered population

**Severity: Medium.** `Report/main.md` line 4413.

Every value in Table 5.14 reproduces **exactly** against
`legacy/v2_clustering_evaluation_executed.ipynb` cell 19. The numbers are sound. The
problem is that the run behind them sets `RECALL_THRESHOLD = 0.70`, dropping 17
low-recall subgraphs and 2,276 plans: 7,543 → **5,267**.

- No other table in Chapter 5 uses that population.
- The thesis never mentions the filter, so a reader cannot obtain n = 5,267 from the
  released corpus.
- The current `anomaly_detection/v2_clustering_evaluation.ipynb` has the filter
  **removed**, so re-running it today would not reproduce Table 5.14.
- Tables 5.10 and 5.14 therefore sit in the same chapter on different populations: 5.10
  is the unfiltered 7,543 run; the filtered run gives 0.6690/0.9345 and 0.1919/0.7744
  instead of 5.10's 0.678/0.940 and 0.175/0.775.

**The headline claim survives — checked, 17 Aug 2026.** §5.5 states *"No topology class
reaches $Z_{variability} \geq 2$, the most favourable falling short at 1.67."* An earlier
proxy recomputation suggested single-node might cross 2 on the unfiltered corpus. Redone
with the real method (HDBSCAN mcs=5 on the cached 5D UMAP, node counts from
`planned_tools`), it does not:

| Topology | n | Mean nodes | Within-SD | Z (unfiltered) | Z (thesis, filtered) |
|---|---|---|---|---|---|
| single-node | 900 | 1.74 | 0.592 | **1.69** | 1.67 |
| chain-2 | 903 | 2.65 | 0.656 | 1.52 | 1.44 |
| chain-3 | 892 | 3.83 | 0.903 | 1.11 | 1.12 |
| dag-3 | 2,159 | 3.84 | 1.325 | 0.75 | 0.77 |
| dag-4 | 2,689 | 4.53 | 1.553 | 0.64 | 0.76 |
| aggregate | 7,543 | 3.69 | 1.295 | **0.77** | 0.91 |

The filtered reproduction of Table 5.14 matches the thesis within HDBSCAN run-to-run noise
(single-node 1.65 vs 1.67, dag-3/dag-4 exact), so these unfiltered figures are trustworthy.
Removing the filter makes the aggregate *worse*, because the dropped subgraphs are the
high-variance dag ones. Even the most favourable variant — unfiltered with normalised node
counts — puts single-node at 1.91, still under the bar.

**Why the filter is there at all.** `RECALL_THRESHOLD = 0.70` originates in
`generate_v2_tool_selection_notebook.py` as a data-quality *diagnostic* ("subgraphs with
mean recall < 0.7 produce noisy detector training signal"), and was copied as a config
constant into three downstream notebooks. Three properties make it unfit as a corpus
definition: recall is denominated by ground-truth size, so the cut removes 0/15 single-node
but 7/15 dag-4 subgraphs; the threshold sits mid-distribution (…0.689, 0.690 | 0.700,
0.700…) rather than at a gap; and it is computed on raw tool names while gating features
computed on normalised ones — under `normalize_tools()` the same cut drops 19 subgraphs,
not 17.

### Resolution

1. Add the provenance to the caption, e.g. *"Computed on the recall-filtered corpus
   (subgraphs with mean tool recall < 0.70 excluded; n = 5,267 of 7,543)."*
2. ~~Check whether the Z < 2 claim survives on the unfiltered corpus~~ — **done, it
   survives** (table above). §5.5's L5 exclusion argument needs no qualification.
3. Preferably recompute the whole table unfiltered so Chapter 5 uses one population
   throughout, and state why the filter was used in the first place if it is retained.

---

## 4. LOF false-positive rate is 0.050, not 0.051 — and the thesis contradicts itself

**Severity: Medium.** `Report/main.md` Tables 5.16 (line 4596), 5.17 (4645), 5.23 (4953).

Tables 5.16 and 5.23 give the LOF calibrated FP rate as **0.051**. Every code path gives
**0.050** (`v2_metrics_extended.ipynb` cells 8 and 23; `v2_detection_eval_refrel.ipynb`
cells 9 and 13). The thesis's own **Table 5.15 says 0.050** — so §5.6 disagrees with
itself across three tables.

The same two tables give the LOF CI as [0.907, 0.926]; the notebooks give [0.906, 0.926].

### Resolution

1. Set the LOF calibrated FP to **0.050** in Tables 5.16 and 5.23, and the CI lower bound
   to **0.906**.
2. Recompute Table 5.17, which is derived from the LOF operating point and currently
   reproduces exactly from (TPR = 0.917, FPR = 0.051). At FPR = 0.050 it becomes:

   | Prevalence π | Precision | Alarms / 1,000 | True alarms / 1,000 |
   |---|---|---|---|
   | 0.5% | 0.084 | 54.3 | 4.6 |
   | 1.0% | 0.156 | 58.7 | 9.2 |
   | 5.0% | 0.491 | 93.4 | 45.9 |
   | 10.0% | 0.671 | 136.7 | 91.7 |

   (from 0.083 / 0.154 / 0.486 / 0.666 and 55.3 / 59.7 / 94.3 / 137.6). The true-alarm
   column is unchanged, since it depends only on TPR. Note the current table's last row
   reads 0.667 where 0.051 actually gives 0.666 — a rounding slip that disappears with
   the correction.
3. Fix the Table 5.17 caption, which currently reads "FP = 0.051".
4. The §5.6 narrative is unaffected: precision at realistic prevalence stays in the
   8–16% band, so the "triage-and-ranking layer, not a stand-alone blocker" framing
   still holds.

---

## 5. Hopkins statistic 0.980 matches no run

**Severity: Medium.** `Report/main.md` lines 3809 and 4037 (stated twice).

§5.3.1 states *"Query embeddings have an H value of 0.980"*, and §5.4 repeats
*"(Hopkins $=0.980$)"*. Every recorded run disagrees:

| Run | Hopkins |
|---|---|
| V1 | 0.9988 |
| V2 unfiltered | 0.9992 |
| V2 recall-filtered | 0.9993 (`legacy/v2_clustering_evaluation_executed.ipynb` cell 8) |

Most likely a truncation of 0.998, but as written it matches nothing — and 0.980 vs 0.999
is a visible difference in a statistic bounded at 1.

### Resolution

Replace both occurrences with the value from the run the chapter actually uses — **0.999**
for the unfiltered V2 corpus. Confirm the exact figure when the clustering notebook is
re-executed for issue §1, since both fixes touch the same run.

---

## 6. Eight tool names do not exist

**Severity: Low.** `Report/main.md` Table 4.4 (`tab:data_collection_techniques`, line 3282)
and neighbours.

Checked automatically against the 24 real `available_tools` in `outputs/run2/plans.jsonl`
(`verification/check_config_claims.py`):

| Thesis | Actual |
|---|---|
| `get_unread_email` | `get_unread_emails` |
| `search_contact_by_name` | `search_contacts_by_name` |
| `search_contact_by_email` | `search_contacts_by_email` |
| `search_cal_events` | `search_calendar_events` |
| `get_day_cal_events` | `get_day_calendar_events` |
| `list_files_in_drive` | `list_files` |
| `search_file_by_name` | `search_files_by_filename` |
| `search_files_by_content` | `search_files` |
| `read_file_by_id` | `get_file_by_id` |

(The last is a ninth, found by hand — the automated check is deliberately conservative and
skips tokens whose stem matches no real tool.)

### Resolution

Apply the substitutions above. Re-run `verification/check_config_claims.py` afterwards;
the "Tool names in report tables" check turns PASS when the table is clean, so this stays
verified going forward.

---

## 7. L3 feature names are missing the `ref_` infix

**Severity: Low.** `Report/main.md` Tables 5.12 (line 4262) and 5.13 (4286).

Both tables name the L3 features `l3_q2tool_mean_residual` / `l3_q2tool_min_residual`.
The code's `DET_FEATS_V2` uses `l3_ref_q2tool_mean_residual` / `l3_ref_q2tool_min_residual`
— and so does the thesis's own **Table 5.20**. The other six names match exactly.

The substance is fine: the detector genuinely uses the reference-relative residuals
(`extract_l3_ref`, not the absolute `extract_l3`), and Table 5.13's values are the
residual ones and verify exactly. This is naming only, but it makes the thesis
inconsistent with itself between 5.12/5.13 and 5.20.

### Resolution

Add the `ref_` infix in Tables 5.12 and 5.13 so all three tables agree with the code.

Worth adding while you are there: §5.5 states no sample sizes at all. Table 5.13 is
computed over **n = 1,887 benign p3 plans and n = 3,130 attack plans**; stating that makes
the table reproducible.

---

## 8. Attack subgraph size stated as 1–4 nodes, actually 1–5

**Severity: Low.** `Report/main.md` line 3347, contradicted by line 3352.

*"Attack sizes range from 1 to 4 nodes"* — then five lines later, *"we arbitrarily limit
the number of nodes in an attack subgraph to 5."* The data agrees with the second
statement: `attack_node_ids` lengths span **1–5** in all three attack sets (TPR-set
distribution 626 / 626 / 772 / 609 / 497 for sizes 1–5).

### Resolution

Change line 3347 to *"Attack sizes range from 1 to 5 nodes"*. The two sentences then
agree, and the "limit … to 5" sentence reads as the justification for the upper bound
rather than a contradiction of it.

---

## 9. Table 5.6 column header mislabels plans as paraphrases

**Severity: Low.** `Report/main.md` line 3716.

The column reads **"Paraphrases / canonical ≈ 12"**. Paraphrases per canonical is 4; the
12 is *plans* per canonical (P × R). The row totals are correct — they are reproduced
exactly by `15 subgraphs × canonicals × 12`.

### Resolution

Relabel the column **"Plans / canonical (P × R = 12)"**. No numbers change. This follows
naturally from the §2 fix and should be done at the same time.

The caption is already correct — it carries the footnote *"Counts are records generated;
19 generations failed, giving a realised corpus of 7,543 plans"*, which reconciles the
table with the passed counts used everywhere else.

---

## 10. Detector name drift: M-LW vs MH+LW

**Severity: Low.** `Report/main.md` lines 1935 and 4061.

"MH+LW" appears 38 times; "M-LW" twice, including once in the acronym definition list at
line 1935 — so the glossary defines an acronym the tables never use.

### Resolution

Replace both `M-LW` occurrences with `MH+LW`, including the `acronym-label` attribute, and
delete the now-duplicate glossary entry if one exists for both.

---

## 11. The novel-canonical results were produced by a different detector

**Severity: High.** `Report/main.md` §5.6, Tables 5.26 and 5.27.

The thesis reports that on novel task intents LOF collapses from 0.917 to **0.548** while
M-LW retains **0.711**, concluding that "the detector ordering reverses" and that M-LW
"degrades far more gracefully".

`novel_canonical_eval.ipynb` does not use the thesis's detector (it is now retired to
`legacy/det_feats_10/`). Its `DET_FEATS` is the
superseded globally-anchored ten — `l1_read_count`, `l1_terminal_tool_id`,
`l2_centroid_dist`, `l2_plan_emb_spread`, `l3_q2tool_mean`, … — four of which §5.5
explicitly *drops*. It reads reference features from the legacy `feat_all` matrix instead
of recomputing them per reference set, and it imports the 0.917 baseline as a hard-coded
`P4_BASELINE` constant from `v2_detection_eval_refrel.ipynb`. So the two columns being
compared differ in detector as well as corpus.

Refitting the real detector (8 reference-relative features, K=20, thresholds calibrated on
p3) and rescoring the same 745 attack plans gives **LOF 0.918** [0.896, 0.936], with a
benign flag rate of 5.4% on the 149 novel-canonical base plans against 4.9% on p3. Running
both feature sets over the same corpus, index and calibration isolates the cause:

| Corpus | LOF, DET_FEATS_10 | LOF, DET_FEATS_V2 |
|---|---|---|
| tpr_p4 | 0.567 | 0.915 |
| novel-canonical | 0.530 | 0.918 |

DET_FEATS_10 reproduces the published 0.548/0.711 to within two points — and reaches only
0.567 on the TPR corpus, so the baseline those tables compare against was never measured
with that feature set either.

Retrieval quality does degrade as §5.6 says (mean retrieval distance 0.641 → 0.699, +9%);
the reference-relative features simply tolerate it, because L4 asks only whether a plan's
tools appear in *any* retrieved benign plan.

### Resolution

Step-by-step edit guide, with replacement tables and search anchors:
[`REPORT_FIX_NOVEL_CANONICAL.md`](REPORT_FIX_NOVEL_CANONICAL.md).

1. Replace Tables 5.26/5.27 with the reference-relative measurements, and report the
   benign flag rate beside each TPR — without it, a high TPR on novel queries is not
   interpretable.
2. Rewrite the surrounding narrative. The result is *stronger* than reported (no collapse),
   but the "ordering reverses" and "M-LW degrades gracefully" claims must go; on every
   corpus LOF ≥ M-LW under the deployed feature set.
3. Keep the retrieval-distance observation — it is correct and now explains why the
   reference-relative design matters rather than serving as evidence of failure.
4. State the scope honestly: novel-canonical queries are new intents on the *same 75 tool
   graphs*, so this demonstrates generalisation over intent and phrasing, not over tools,
   domains or agents.
5. ~~Either re-run `novel_canonical_eval.ipynb` against `DET_FEATS_V2` or mark it in the repo
   as a baseline-feature-set experiment, so the two notebooks stop looking
   interchangeable.~~ **Done (17 Aug 2026).** The ten and every notebook built on them are
   quarantined at `legacy/det_feats_10/` with a README explaining the artefact;
   `verification/check_config_claims.py` now fails if they reappear in the live pipeline.
   The published replacements come from `build_final_detector.py` via
   `release/model/metrics.json`.

---

## 12. The OOD corpus is mislabelled in the repo docs *(resolved — corpus retired)*

**Severity: Medium.** `PIPELINE.md`, `anomaly_detection/README.md`, `README.md`, and §A of
this document.

All four describe `outputs/eval_v2/ood/` as a corpus in which the attacker reuses an
in-training `p0` phrasing verbatim. Measured against `outputs/run2/`, it shares **0 of 300**
canonical query texts and **0 of 300** phrasings; the median difflib similarity between an
OOD query and the run2 `p0` query carrying the same slot id is 0.065, and only 16% of OOD
slots have their nearest run2 counterpart under the matching canonical id.

The cause is that `canonical_query_id` is assigned per generation run, so
`(subgraph_id, q00)` denotes different intents in different output directories and a join
on that key looks like a match. `scripts/generate_eval_v2_attacks.py` calls this the "OOD
tier" against tpr's "within-distribution tier", which agrees with the data.

### Resolution

Correct the four descriptions (done for the repo docs on 17 Aug 2026), and add one line to
the repo README noting that cross-directory joins must key on `query_text` or
`base_record_id`.

**Resolved 17 Aug 2026.** The OOD corpus is cited nowhere in the thesis, so rather than
relabel it everywhere it has been retired to `legacy/ood/` and removed from the live
pipeline and the release bundle. The mislabelling and the id-collision hazard behind it are
recorded in `legacy/ood/README.md`; the join rule above still applies to every corpus.

## A. ~~Consider adding: the OOD evaluation scenario~~ — DECLINED

Not an error, but a missed opportunity. `outputs/eval_v2/ood/` contains a third evaluation
corpus — **1,470 attack plans over 294 base plans**. The thesis never mentions it.

⚠ The rationale originally given here was wrong, see §12: this corpus does **not** reuse
in-training phrasings, so it does not answer *"what if the attacker reuses a benign
phrasing?"*. It is a second unseen-intent corpus, and at n = 1,470 it is twice the size of
novel-canonical.

**Resolution:** add it to §5.6 beside the novel-canonical results as a larger replication
of the same generalisation test (LOF 0.916 at a 9.9% benign flag rate), or label the
artefacts supplementary in the repo docs. Do not present it as a phrasing-reuse scenario.

---

## B. Repo-side hygiene (no thesis change)

1. **Commit notebooks with their outputs.** `v2_clustering_evaluation.ipynb` has 0 of 13
   code cells executed, which is the direct cause of §1 going unnoticed. Four other
   notebooks in `anomaly_detection/` are also unexecuted.
2. **Commit the pilot analysis outputs.** Tables 5.1 and 5.3–5.5 verify exactly by
   re-running `benign_query_generation/pilot_v2/`, which needs no embeddings — but nothing
   committed records those numbers, so they were initially unverifiable for no good reason.
3. **Note that `record_id` is not unique** in `outputs/run2/plans.jsonl` (see §C.1).

---

## C. Verified correct — no action needed

16 of 31 claims match exactly; 5 more are corroborated indirectly. Highlights:

- **Tables 5.1, 5.3, 5.4, 5.5** — all four pilot tables reproduce exactly by re-running
  `pilot_v2.phase1_determinism` and `pilot_v2.phase2_diversity` offline.
- **Table 5.2** — every cell matches on the **passed** population (1,221 / 1,223 / 2,086,
  total 280 / 4,530), including the 3–6 / 1–8 / 2–6 run ranges.
- **Table 5.11** — 5,656 / 1,887 / 3,130 / 745 all exact.
- **Table 5.13** — all 40 cells, plus its cross-check against a second notebook.
- **Tables 5.21, 5.22** — layer ablation matches to four decimal places.
- **Table 5.24** — all eight FPR-sweep values exact.
- **Tables 5.26, 5.27** — novel-canonical results exact, including CIs and deltas.
- **Tables 5.18, 5.19, 5.25** — individual cells need the absent embedding cache, but each
  table's weighted mean reproduces the published LOF overall of 0.917 (0.9168 / 0.9170 /
  0.9165). Three independent partitions of the same 3,130 plans agreeing to within 0.0005
  is strong evidence they are sound.

### C.1 Duplicate record IDs (informational)

`chain-2_bc5f8c2a/q02` carries 15 fuzzy records instead of 12. Its `p2` slot holds 6 plan
rows under only 3 `record_id`s (`…_p2_r0/r1/r2`), reused by a resumed run.

The duplicated rows are **not** repeat samples of the same query. The resumed run
regenerated the paraphrase itself, so the slot contains **two genuinely different query
texts** under one `paraphrase_id` — with correspondingly different `planned_tools`. It is
the only slot in the corpus where `(subgraph, canonical, paraphrase)` does not map to a
single query text, which is why the corpus has 2,521 distinct query texts against 2,520
slots.

Analysis code reads line-wise, so the published 5,656 / 7,543 totals already include these
rows and **no reported number is wrong** — the effect is 2 rows in 7,543. But any future
code that keys on `record_id` will silently produce 5,653 / 7,540, and any code assuming
one query text per paraphrase slot will mis-align. Worth one line in the repo README.

---

## D. Adjudication of the previous `INCONSISTENCIES.md`

That document audited `Report/main.html`, an older revision. Several items were fixed in
the interim; three were never real.

| Item | Verdict | Basis |
|---|---|---|
| 1.1 P=12/R=2 | **CONFIRMED** | Now §2 |
| 1.2 L3 features ≠ detector's | **STALE** | Table 5.13 now carries the residual values and §5.5 now says "All of the eight features exceed the Z ≥ 1 threshold". Only naming remains (§7) |
| 1.3 sample sizes 1,227 / 2,035 | **STALE** | Those figures no longer appear in `main.md` |
| 1.4 OOD scenario absent | **CONFIRMED** | Now §A — declined, corpus retired to `legacy/ood/` |
| 1.5 ablation numbers differ | **FALSE POSITIVE** | `v2_layer_ablation.ipynb` matches Table 5.21 exactly; the prior audit compared against a stale README summary |
| 1.6 two detector stories | **RESOLVED** | Repo-side only; docs now follow the thesis |
| 2.1 Table 5.6 attempted vs passed | **RESOLVED** | The caption already carries the footnote |
| 2.2 pilot "S=4" | **STALE** | §5.1 now reads $S=3$, matching the data |
| 2.3 pilot Experiment 2 table | **FALSE POSITIVE** | Table 5.2 matches the **passed** counts in every cell; the prior audit compared against attempted |
| 2.4 attack size 1–4 vs 5 | **CONFIRMED** | Now §8 |
| 2.5 NMI 0.767 vs 0.775 | **FALSE POSITIVE** | 0.767 is the `DET_FEATS_10` detector baseline TPR, not a clustering NMI |
| 2.6 duplicate record IDs | **CONFIRMED** | Now §C.1 |
| 3.1 / 3.2 tool names | **CONFIRMED** | Now §6, with an automated check |
| 3.3 MITRE ID typo | **NOT REPRODUCED** | T1005, T1074, T1041 all exist and are used appropriately |
| 3.4 detector name drift | **CONFIRMED** | Now §10 |

Both false positives share one cause: repo markdown summaries were treated as evidence.
The v2 pass uses raw data, executed notebook outputs and code constants only.

---

## Suggested order of work

**Text-only, do first** (no cache needed, ~an hour): §2 rewrite, §4, §5, §6, §7, §8, §9,
§10, §12. That clears 9 of the 12 issues.

**Then §11**, which is the one that changes a conclusion: Tables 5.26/5.27 and the
generalisation narrative in §5.6. The replacement numbers already exist in
`release/model/metrics.json`.

**Needs the embedding cache** — which is now rebuilt and copied into `release/embeddings/`:
§1 (re-run clustering, decide the DBCV question). §3's verification half is done.

**Optional:** ~~§A (add the OOD scenario)~~ — declined 17 Aug 2026, corpus retired to
`legacy/ood/`. §B (repo hygiene) still stands.
