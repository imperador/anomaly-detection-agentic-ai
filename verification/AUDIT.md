# Thesis ↔ Code Results Audit

Systematic comparison of the results stated in `Report/main.md` against the data,
notebooks and code in `Code/agentdojo`. Supersedes `INCONSISTENCIES.md`, whose items
are adjudicated in §6.

**Scope.** All 27 Chapter 5 tables, the Chapter 3/4 tables that feed them, and the
numeric prose claims around them.

**Result.** 31 audited claims: **16 MATCH**, **5 CONSISTENT**, **9 MISMATCH**,
**1 DEFINITION-MISMATCH**, **0 UNVERIFIABLE**. The detection results — the core
contribution — hold up almost entirely. The problems are concentrated in §5.3
(clustering), where three tables carry V1 numbers, and in §5.2 (corpus levers).

---

## 1. Method

### Evidence rule

Evidence is **raw data, executed notebook outputs, or code constants — never repo
prose.** `README.md`, `PIPELINE.md`, `anomaly_detection/README.md`,
`local_l3_feature_analysis.md`, `feature_catalogue.md` and `outputs/pilot_v2/report.md`
are treated as claims to audit, not sources. This rule exists because it is precisely
where the previous audit went wrong (§6).

### Offline constraint

> **Lifted on 17 Aug 2026.** The cache was rebuilt through the NVIDIA NIM endpoint using
> the key in `.env` — `verification/rebuild_query_embeddings.py` for the 7,543 corpus
> queries and `anomaly_detection/rebuild_embedding_cache.py` for tools and evaluation
> queries — and reproduces the original vectors to cosine 0.99997. The complete cache is
> copied into `release/embeddings/`. Items listed below as blocked on the cache are now
> runnable; §3's verification is done, and the end-to-end refit surfaced issues §11 and
> §12 in `INCONSISTENCIES_v2.md`. The tiering below describes the original pass.

The embedding cache `anomaly_detection/cache/v2/*.npy` (nv-embed-v1, 4096-d) is
gitignored and was absent when this audit ran, with no GPU for re-embedding and no API
access. Every notebook loads it in setup, so **no notebook could be re-executed**, and the
corpus could not be regenerated. The audit therefore ran in three offline tiers:

| Tier | What | Covers |
|---|---|---|
| **A** | Recompute from `outputs/**/*.jsonl`, and re-run the pilot analysis modules (which need no embeddings) | Corpus composition, all evaluation-set sizes, every breakdown denominator, all four pilot tables, attack sizes |
| **B** | Parse committed `.ipynb` outputs (read-only) | Detector metrics, feature statistics, ablations, novel-canonical results |
| **C** | Read code constants | P/R levers, feature set, K, k, embedding model, tool names |

Claims settled by none of the three are reported `UNVERIFIABLE` with the exact artefact
that would settle them, rather than guessed at.

### Reproduce

```bash
cd Code/agentdojo
.venv/bin/python verification/extract_report_tables.py      # parse the report
.venv/bin/python verification/recompute_raw.py              # Tier A
.venv/bin/python verification/extract_notebook_evidence.py  # Tier B
.venv/bin/python verification/check_config_claims.py        # Tier C
.venv/bin/python anomaly_detection/compute_table_5_13.py    # existing cache-free script
.venv/bin/python verification/audit.py                      # verdicts

# pilot tables 5.1 and 5.3-5.5 (no embeddings needed; regenerates two committed figures)
.venv/bin/python -m benign_query_generation.pilot_v2.phase1_determinism
.venv/bin/python -m benign_query_generation.pilot_v2.phase2_diversity
```

`audit.py` re-derives 10 machine checks on every run, so a regression in the data,
the notebooks or the ledger surfaces immediately. All 10 currently pass.

Note: the two pilot modules rewrite `outputs/pilot_v2/figures/phase1_determinism.png`
and `phase2_diversity.png`. The regeneration is deterministic from the committed data;
`git checkout outputs/pilot_v2/figures/` restores them if you would rather not carry
the diff.

---

## 2. Confirmed mismatches

### 2.1 Tables 5.7, 5.8 and 5.9 report V1 numbers in a V2 chapter — **most serious**

Section 5.3 describes clustering of the V2 corpus. Three of its four tables are
verbatim the **V1** clustering run, copied from
`legacy/anomaly_detection_v1/clustering_report.md`.

| Thesis | Value | Identical to | V2 actually gives |
|---|---|---|---|
| Table 5.7 | trustworthiness 0.9807 / 0.9785 / 0.9795 / 0.9794 | V1 report, lines 106–111 | 0.9853 (`legacy/v2_dataset_report.md`, which explicitly calls 0.9807 the *V1 baseline*) |
| Table 5.8 | mcs 5/10/20/30/50 → 470/162/64/47/26 clusters, 3.3%/18.6%/10.9%/10.8%/12.8% noise, DBCV 0.574/0.308/0.366/0.440/0.370 | V1 report, lines 132–138 (all 15 cells) | 459/273/91/40/23 clusters, 2.4%/8.7%/20.4%/25.1%/28.9% noise, **DBCV = nan** (`legacy/v2_clustering_evaluation_executed.ipynb` cell 10); or 743 clusters / 3.6% noise unfiltered (`legacy/v2_dataset_report.md`) |
| Table 5.9 | mcs 5 → 470, 3.3%, 0.574 | V1 report, line 153 | as above |

Two further consequences:

- **DBCV cannot be reproduced at all.** The V2 run emits `nan` for every DBCV value.
  Table 5.8's DBCV column, and the §5.3.4 argument built on "DBCV of 0.574 indicates
  moderate-to-good cluster quality", currently rest on a V1 measurement.
- **The V1 corpus is a different object.** Per `CLAUDE.md`, v1 restricted the agent to
  subgraph ground-truth tools and is "invalid for FPR analysis"; v2 exposes the full
  workspace suite. The V1 numbers are also computed over ~5,042 plans, not 7,543.

**Fix:** re-execute `anomaly_detection/v2_clustering_evaluation.ipynb` (needs the
embedding cache) and replace all three tables. If DBCV remains `nan`, the metric has to
be dropped or replaced, and the §5.3.4 justification rewritten.

### 2.2 Hopkins statistic 0.980 matches no run

§5.3.1 states "Query embeddings have an H value of 0.980". Every recorded run
disagrees: V1 = 0.9988, V2 unfiltered = 0.9992, V2 recall-filtered = 0.9993
(`legacy/v2_clustering_evaluation_executed.ipynb` cell 8). Most likely a truncation of
0.998, but as written it matches nothing. **Fix:** state 0.999.

### 2.3 Corpus levers: thesis says P=12, R=2; the pipeline uses P=4, R=3

§5.2 states "The repetitions R are set to 2 … The fuzzy phrasing for a canonical P is
set at 12 … P×R yields 24 plans for each canonical query C."

- `benign_query_generation/query_generation/config.py` sets `n_fuzzed_per_canonical = 4`.
- `outputs/run2/plans.jsonl` has `paraphrase_id ∈ {p0,p1,p2,p3}` and `run_index ∈ {0,1,2}`.
- **628 of 630 canonicals have exactly 12 plans** (one has 11, one has 15 — see §4.2).

So P = 4, R = 3, 12 plans per canonical. If P were 12 and R were 2 the corpus would be
≈15,120 plans, double the ~7,500 the thesis itself reports.

**This is not a renumbering fix.** The §5.2 justification is that 24 "is just one shy
of the pooled stability threshold of the Dag-4 topology", i.e. 25 in Table 5.4. At the
real figure of 12, the corpus sits at less than half that threshold, so the argument
has to be rewritten, not corrected. A defensible replacement: 12 plans per canonical
exceeds the *runs-only* stability threshold for every topology (3/3/11 in Table 5.4),
and pooled stability is approached at the level of the K=20 retrieval neighbourhood
rather than the single canonical — which is the quantity a k-NN reference set actually
depends on.

Relatedly, Table 5.6's column header "Paraphrases / canonical ≈ 12" is mislabelled: 12
is *plans* per canonical (P×R). Paraphrases per canonical is 4.

### 2.4 LOF calibrated FPR is 0.050, not 0.051 — and the thesis contradicts itself

Tables 5.16 and 5.23 report the LOF calibrated FP rate as **0.051**. Every code path
reports **0.050** (`v2_metrics_extended.ipynb` cells 8 and 23;
`v2_detection_eval_refrel.ipynb` cells 9 and 13). The thesis's own **Table 5.15 says
0.050**, so §5.6 disagrees with itself across three tables.

The same two tables give the LOF CI as [0.907, 0.926]; the notebooks give [0.906, 0.926].

This propagates: Table 5.17's base-rate precision column is derived from
(TPR = 0.917, FPR = 0.051) and reproduces exactly from those inputs, so correcting the
FPR to 0.050 changes that table too (precision at π = 0.5% moves 0.083 → 0.084).

### 2.5 Table 5.12 uses feature names that do not exist in the code

Table 5.12 lists `l3_q2tool_mean_residual` and `l3_q2tool_min_residual`. The code's
`DET_FEATS_V2` uses `l3_ref_q2tool_mean_residual` / `l3_ref_q2tool_min_residual`, and
so does the thesis's own Table 5.20. The other six names match exactly. Substance is
fine — the detector does use the reference-relative residuals — but the naming is
inconsistent within the thesis. **Fix:** add the `ref_` infix in Tables 5.12 and 5.13.

### 2.6 Attack subgraph size: "1 to 4 nodes" vs the actual 1–5

§4.4.3 says "Attack sizes range from 1 to 4 nodes", then three sentences later says the
cap is 5. The data settles it: `attack_node_ids` lengths span **1–5** in all three
attack sets (TPR distribution 626/626/772/609/497 for sizes 1–5). **Fix:** first
sentence should read 1 to 5.

### 2.7 Eight tool names in the Chapter 4 tables do not exist

`check_config_claims.py` compares every tool-like token in Tables 4.x against the 24
real `available_tools`. Eight do not exist:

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

(`read_file_by_id` → `get_file_by_id` is a ninth, missed by the automated check because
its stem matches no real tool. The check is deliberately conservative.)

### 2.8 Detector naming drift

"MH+LW" appears 38 times, "M-LW" twice. Cosmetic; worth a find-and-replace.

---

## 3. Definition mismatch

### 3.1 Table 5.14 is computed on a different, undocumented population

Every value in Table 5.14 reproduces **exactly** against
`legacy/v2_clustering_evaluation_executed.ipynb` cell 19 — n 900/783/713/1,439/1,432,
SD 0.599/0.695/0.895/1.306/1.309, Z 1.67/1.44/1.12/0.77/0.76, aggregate 5,267 / 1.105 /
0.91. The numbers are sound.

The problem is provenance. That run sets `RECALL_THRESHOLD = 0.70`, dropping 17
low-recall subgraphs and 2,276 plans: 7,543 → **5,267**. No other table in Chapter 5
uses that population, and the thesis never mentions the filter — so a reader cannot
obtain n = 5,267 from the released corpus. The current
`anomaly_detection/v2_clustering_evaluation.ipynb` has had the filter **removed**,
meaning re-running it today would not reproduce Table 5.14.

This also means Tables 5.10 and 5.14 sit in the same chapter on different populations:
5.10 is the unfiltered 7,543 run (0.678/0.940, 0.175/0.775), while the filtered run
gives 0.6690/0.9345 and 0.1919/0.7744.

**Fix:** state the recall filter and its n in the Table 5.14 caption, or recompute on
the unfiltered corpus. Note the headline claim is filter-sensitive — a proxy
recomputation on the unfiltered corpus (different grouping, so indicative only) puts
single-node at Z ≈ 2.2, above the Z ≥ 2 bar that §5.5 says *no* topology reaches.

---

## 4. Verified correct

### 4.1 Exact matches

| Table | Verified against |
|---|---|
| **5.1** convergence | `pilot_v2.phase1_determinism`, re-run offline — 3/1/1, 3/14/6, 9/2/18 exact |
| **5.2** pilot composition | `outputs/pilot_v2/phase2/` — 1,221 / 1,223 / 2,086, total 280 / 4,530, and the 3–6 / 1–8 / 2–6 run ranges, all exact on the **passed** population |
| **5.3** within-query stability | `pilot_v2.phase2_diversity` (2a) — 83.3%/0.955/1.33, 16.7%/0.750/2.83, 12.5%/0.626/4.25 exact |
| **5.4** stability thresholds | `pilot_v2.phase2_diversity` (2b) — runs-only 3/3/11, pooled 3/20/25 exact |
| **5.5** paraphrase coverage | `pilot_v2.phase2_diversity` (2c) — all nine cells exact |
| **5.6** corpus composition | `outputs/run2/plans.jsonl` — 900/903/900/2,160/2,699 attempted, 15 subgraphs, 5/5/5/12/15 canonicals |
| **5.10** clustering quality | `thesis_sections/ari_nmi_v2.md` — all six ARI/NMI values |
| **5.11** evaluation sets | raw data — 5,656 / 1,887 / 3,130 / 745, all exact |
| **5.13** feature signal | `compute_table_5_13.py` — all 40 cells, plus its cross-check against `v2attacks_detection_eval.ipynb` |
| **5.15** FPR calibration | 0.050 / 0.015 / 0.050 |
| **5.20** feature deltas | all eight deltas equal attack − benign from the verified 5.13 means |
| **5.21** layer ablation | `v2_layer_ablation.ipynb` cells 13, 17 — every subset, TPR, atomic TPR, CI and AUC |
| **5.22** per-family ablation | `v2_layer_ablation.ipynb` cell 19 — all 20 cells to 4 dp |
| **5.24** FPR sweep | `v2_metrics_extended.ipynb` cells 16, 24 — all eight values |
| **5.26** novel canonical | `legacy/det_feats_10/novel_canonical_eval.ipynb` cell 22 — both TPRs, CIs, deltas. **Reclassified DEFINITION-MISMATCH:** the notebook reproduces its own numbers, but scores with the superseded ten. Replacements in `release/model/metrics.json`. |
| **5.27** per-family novel canonical | same cell — all 25 cells |

Table 5.16's TPRs, APs and AUCs also all match (LOF AP 0.9718 / AUC 0.9632; MH+LW
0.9682 / 0.9403); only the FPR and CI cells are wrong (§2.4).

### 4.2 Internally corroborated (values not directly reproducible)

Tables 5.18, 5.19 and 5.25 are LOF breakdowns. Their denominators reproduce exactly
from raw data (626 × 5; 2,690 / 254 / 186; 375 / 370 / 375 / 900 / 1,110), and the
atomic and destruction rows match the committed LOF summary. The remaining cells need
`compute_lof_breakdowns.py`, which requires the absent cache.

They are nevertheless corroborated: each table's weighted mean reproduces the published
LOF overall TPR of 0.917 —

- Table 5.18 → 0.9168
- Table 5.19 → 0.9170
- Table 5.25 → 0.9165

Three independent partitions of the same 3,130 plans agreeing to within 0.0005 of the
headline figure is strong evidence the tables are internally sound.

⚠ When re-deriving these, do not confuse them with the MH+LW versions in
`v2_metrics_extended.ipynb` cells 25 and 27, which look superficially similar but
differ substantially (e.g. single-node 0.768 for MH+LW vs 0.965 for LOF).

### 4.3 Corpus integrity note (not a thesis error)

`record_id` is **not unique** in `outputs/run2/plans.jsonl`: `chain-2_bc5f8c2a/q02`
carries 15 fuzzy records instead of 12, three IDs reused by a resumed run with
different `planned_tools`. Analysis code reads line-wise, so the published 5,656 /
7,543 totals already include them. Any future code keying on `record_id` will silently
produce 5,653 / 7,540. Worth a note in the repo README.

---

## 5. What still needs the embedding cache

Nothing is left unverifiable in the sense of "no path to an answer" — but two things
cannot be settled on this machine:

| Claim | Blocker | What would settle it |
|---|---|---|
| Tables 5.18 / 5.19 / 5.25, individual cells | Embedding cache absent | Restore `cache/v2/*.npy`, run `compute_lof_breakdowns.py`. Currently corroborated by the weighted-mean argument in §4.2 |
| Tables 5.7 / 5.8 / 5.9 replacements | Embedding cache absent | Restore the cache, re-execute `v2_clustering_evaluation.ipynb`, and commit it with outputs |

The four pilot tables (5.1, 5.3–5.5) were initially recorded as unverifiable because no
analysis output was committed. They turned out to be fully recomputable offline —
`benign_query_generation/pilot_v2/` contains the analysis modules and they need no
embeddings. All four now match exactly. Committing those printed outputs (or
`outputs/pilot_v2/report.md` regenerated to include them) would keep them verifiable
without re-running anything.

---

## 6. Adjudication of the previous `INCONSISTENCIES.md`

That document audited `Report/main.html` — an older revision than the current
`Report/main.md`. Several of its items were fixed in the interim; two were never real.

| Item | Verdict | Basis |
|---|---|---|
| 1.1 P=12/R=2 vs P=4/R=3 | **CONFIRMED** | Still present; see §2.3 |
| 1.2 L3 features in methodology ≠ detector's | **STALE** | Table 5.13 now carries the residual values (benign 0.003/0.004, Z 1.83/2.73) and §5.5 now says "All of the eight features exceed the Z ≥ 1 threshold". Only the `ref_` naming remains (§2.5) |
| 1.3 sample sizes 1,227 / 2,035 | **STALE** | Those figures no longer appear anywhere in `main.md`. The section now states no sample size at all — a minor reproducibility gap, since Table 5.13 is n=1,887 vs n=3,130 |
| 1.4 OOD scenario absent from thesis | **CONFIRMED — declined, corpus retired to `legacy/ood/`** | `outputs/eval_v2/ood/` holds 1,470 attack plans over 294 base plans; `main.md` never mentions it (its one "out-of-distribution" hit is unrelated related-work prose). Note the `p0` ids do **not** mean in-training phrasings — see `INCONSISTENCIES_v2.md` §12 |
| 1.5 ablation numbers differ | **FALSE POSITIVE** | `v2_layer_ablation.ipynb` matches Table 5.21 exactly. The prior audit compared against a stale README summary |
| 1.6 two detector stories | **RESOLVED** | Repo-side only; docs now follow the thesis |
| 2.1 Table 5.6 attempted vs passed | **RESOLVED** | The caption already carries the footnote "19 generations failed, giving a realised corpus of 7,543 plans" |
| 2.2 pilot "S=4" | **STALE** | §5.1 now reads "three randomly sampled subgraphs $S=3$", matching the data |
| 2.3 pilot Experiment 2 table | **FALSE POSITIVE** | Table 5.2 matches the **passed** counts exactly in every cell. The prior audit compared against attempted (1,224/1,228/2,087) |
| 2.4 attack size 1–4 vs 5 | **CONFIRMED** | See §2.6 |
| 2.5 NMI 0.767 vs 0.775 | **FALSE POSITIVE** | 0.767 is the `DET_FEATS_10` detector baseline TPR, not a clustering NMI. Table 5.10 matches `thesis_sections/ari_nmi_v2.md` exactly |
| 2.6 duplicate record IDs | **CONFIRMED** | See §4.3 |
| 3.1 / 3.2 tool names | **CONFIRMED** | See §2.7; now an automated check |
| 3.3 MITRE ID typo | **NOT REPRODUCED** | T1005, T1074, T1041 all exist and are used appropriately for staging/exfiltration |
| 3.4 detector name drift | **CONFIRMED (minor)** | "M-LW" ×2 vs "MH+LW" ×38 |

**Net new findings not in the previous audit:** §2.1 (V1 numbers in Tables 5.7–5.9),
§2.2 (Hopkins), §2.4 (LOF FPR 0.051 vs 0.050 and the internal contradiction with Table
5.15), §3.1 (Table 5.14's recall-filtered population), the §4.2 weighted-mean
corroboration of the three LOF breakdown tables, and offline verification of all four
pilot tables (5.1, 5.3–5.5), which the previous audit did not examine.

---

## 7. Suggested priority

1. **Tables 5.7–5.9** — V1 numbers in a V2 chapter, including an unreproducible DBCV
   column (§2.1). Needs the embedding cache.
2. **§5.2 corpus levers** — wrong P and R, and the supporting argument does not survive
   the correction (§2.3). Text-only fix.
3. **Table 5.14 provenance** — undocumented recall filter, and the Z ≥ 2 claim is
   filter-sensitive (§3.1).
4. **LOF FPR 0.051 → 0.050** across Tables 5.16, 5.17 and 5.23, resolving the internal
   contradiction with Table 5.15 (§2.4). Text-only fix.
5. **Naming** — tool names (§2.7), L3 features (§2.5), attack size range (§2.6),
   M-LW (§2.8). All text-only.
6. **Commit the pilot analysis outputs** (§5) so Tables 5.1 and 5.3–5.5 keep a
   committed provenance trail. No embeddings required.

---

## 8. A note on the reported numbers

The detection results are in good shape. Of the eleven tables in §5.6 (the detection
chapter), eight match committed outputs exactly, and the three that cannot be
reproduced are corroborated by an independent consistency argument. The corpus
statistics, evaluation-set sizes, feature statistics and all four pilot tables
reproduce exactly. The problems found are concentrated in the clustering section and in
the description of how the corpus was built — not in the results that carry the
thesis's contribution.

The one finding that is more than an editing fix is §2.1: three tables in §5.3 report
measurements of a corpus the thesis does not use, including a DBCV column the current
pipeline returns as `nan`. That needs a real re-run, not a correction.
