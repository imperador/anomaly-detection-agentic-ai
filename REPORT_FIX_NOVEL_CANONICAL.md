# Fixing §5.6.8 — the novel-canonical generalisation result

The novel-canonical numbers in the report were produced by a **different detector** from
the one the thesis describes. This document explains what happened, gives the evidence,
and lists every edit needed, in order.

Companion to [`INCONSISTENCIES_v2.md`](INCONSISTENCIES_v2.md) §11. Line numbers refer to
`Report/main.md` (the pandoc export); use the **search anchors** in your `.tex`.

- [ ] **Part 1** — understand the problem (read once)
- [ ] **Part 2** — decide which numbers to publish (one decision, blocks everything else)
- [ ] **Part 3** — the edits: 2 tables, 6 prose blocks
- [x] **Part 4** — ~~optional strengthening~~ **declined**, OOD corpus retired
- [ ] **Part 5** — what *not* to touch

---

# Part 1 — The problem

## 1.1 What the report currently claims

§5.6.8 reports that on novel canonical queries:

| Detector | Novel-canonical TPR | p4 baseline | Δ |
|---|---|---|---|
| LOF (k=7) | 0.548 | 0.917 | −36.9 pp |
| MH+LW | 0.711 | 0.878 | −16.7 pp |

and concludes that "the detector ordering has reversed", that MH+LW "degrades more
gracefully", and that this "establishes that retrieval quality is a genuine load-bearing
component". The claim propagates to the SQ6 answer, the conclusion, and the headline
figures.

## 1.2 What is actually true

Refitting the detector the thesis describes — the eight reference-relative features, K=20
retrieval, thresholds calibrated on p3 — and rescoring the same 745 attack plans:

| Detector | Novel-canonical TPR | 95% CI | Benign FPR | tpr_p4 | Δ |
|---|---|---|---|---|---|
| LOF (k=7) | **0.918** | [0.896, 0.936] | 0.054 | 0.915 | +0.3 pp |
| MH+LW | 0.895 | [0.871, 0.915] | 0.060 | 0.895 | 0.0 pp |

There is no collapse, and no reversal. Every per-family delta falls inside CI overlap.

## 1.3 Why the two disagree — the feature-set mix-up

Two feature sets exist in the codebase. **The report only ever describes the eight**
(§3.5, Tables 5.12/5.13/5.20). The ten is a superseded, globally-anchored baseline that
appears nowhere in the thesis:

| | `DET_FEATS_V2` — **the thesis detector** | `DET_FEATS` (a.k.a. DET_FEATS_10) — superseded baseline |
|---|---|---|
| Size | 8 | 10 |
| Anchoring | **Reference-relative** — every value computed against the K=20 retrieved plans | **Global** — distances to a corpus-wide centroid, absolute counts |
| Defined in | `generate_v2_detection_eval_refrel_notebook.py` | `legacy/det_feats_10/` (retired 17 Aug 2026) |
| Used for | Main TPR/FPR, ablations, everything in §5.6 except §5.6.8 | `v2_detection_eval.ipynb` (baseline) **and `novel_canonical_eval.ipynb`** |

> **Repo status.** The ten are no longer reachable from the live pipeline. All four
> notebooks built on them now sit in `legacy/det_feats_10/` (outputs intact), and
> `verification/check_config_claims.py` fails the build if they return. The only remaining
> use is `anomaly_detection/compare_feature_sets_novel.py`, kept deliberately as the evidence
> for §1.3 below. **This document's Part 3 edits are still outstanding** — the code is clean,
> the thesis text is not.

They are related but not nested — 10 − 4 dropped + 2 new = 8:

| Global (10) | Reference-relative (8) |
|---|---|
| `l1_sensitive_count` | → `l1_sensitive_residual` |
| `l1_act_count` | → `l1_act_residual` |
| `l2_centroid_dist` | → `l2_ref_centroid_dist` |
| `l2_desc_centroid_dist` | → `l2_ref_desc_centroid_dist` |
| `l3_q2tool_mean` | → `l3_ref_q2tool_mean_residual` |
| `l3_q2tool_min` | → `l3_ref_q2tool_min_residual` |
| `l1_terminal_tool_id` | **dropped** |
| `l1_read_count` | **dropped** (inflated by spurious `get_current_day`) |
| `l2_plan_emb_spread` | **dropped** |
| `l3_q2last_cosine` | **dropped** |
| — | **new:** `l4_min_tool_recall_k` |
| — | **new:** `l4_zero_tool_count` |

> Side-fix: `anomaly_detection/README.md` lists the four dropped features as
> `l1_read_count`, `l1_terminal_tool_id`, `l2_plan_emb_spread`, `l2_desc_spread`. The
> fourth is wrong — `l2_desc_spread` was never a member of the ten. The actually-dropped
> fourth is `l3_q2last_cosine`.

`novel_canonical_eval.ipynb` compounds the mismatch three ways:

1. its `DET_FEATS` is the **ten**, not the eight
   (`legacy/det_feats_10/generate_novel_canonical_eval_notebook.py:92`);
2. it reads reference features from the legacy `feat_all` matrix instead of recomputing
   them per reference set — so even the six shared features are the *global* variants;
3. the "p4 baseline" column is not measured at all. It is a hard-coded `P4_BASELINE` dict
   copied from the *other* notebook (line 98), which was produced with the eight.

So the reported Δ is the distance between two feature sets, presented as the distance
between two corpora.

## 1.4 Why the eight hold up where the ten do not

Retrieval quality *does* degrade exactly as §5.6.8 says — mean k-NN retrieval distance
rises from 0.641 (p3) to 0.699 (novel canonical), +9%. That paragraph is correct and
should stay.

What changes is the consequence. L4 — the dominant layer — asks only whether a plan's
tools appear in **any** of the 20 retrieved plans. That question survives a loosely
matched reference set, because the references only have to be *benign*, not *well
matched*. The globally-anchored features, which measure displacement from a corpus-wide
centroid, have no such protection.

The trade shows up where you would expect it. Atomic attacks — the hardest family — go
**up** on novel canonicals (0.751 → 0.805): a looser neighbourhood makes the membership
test fire more readily. The cost lands on the benign side, as a false-positive rate that
drifts from 4.9% to 5.4%.

---

# Part 2 — Evidence, and the one decision to make

## 2.1 How this was established

| Step | Check | Result |
|---|---|---|
| 1 | Refit the detector, rescore the 745 novel-canonical attacks | LOF 0.918, not 0.548 |
| 2 | Confirm the refit is faithful — rescore the tpr_p4 set | 0.915 vs published 0.917; k-NN 0.736 exact |
| 3 | Rule out "flags everything": score the 149 novel-canonical **benign** base plans | 5.4% flagged, vs 4.9% on p3 |
| 4 | Read `novel_canonical_eval.ipynb`'s feature set | the ten, plus a hard-coded baseline |
| 5 | Run **both** feature sets through identical machinery | see below |

Step 5, same corpus, same retrieval index, same calibration procedure:

| Corpus | LOF, the ten | LOF, the eight |
|---|---|---|
| tpr_p4 | 0.567 | 0.915 |
| novel-canonical | **0.530** | **0.918** |

The ten reproduce the published 0.548 / MH+LW 0.711 to within two points — and reach only
0.567 on the *TPR* corpus, so the 0.917 baseline they are compared against was never
measured with them either.

**Caveat.** `feat_all.pkl` no longer exists, so the ten were recomputed from the
notebook's own definitions rather than loaded from its cache, and `l1_terminal_tool_id`
is a `0.0` placeholder in that code path. That is why the reproduction lands at 0.530
rather than exactly 0.548. The attribution is unambiguous in magnitude; the last two
points are not fully accounted for.

**Reproduce:**

```bash
python anomaly_detection/build_final_detector.py        # the eight, all corpora
python anomaly_detection/eval_benign_holdouts.py        # benign FPR per corpus
python anomaly_detection/compare_feature_sets_novel.py  # both feature sets, one corpus
python release/verify_release.py                        # 87 checks incl. all of the above
```

Outputs: `release/model/metrics.json`, `benign_holdout_metrics.json`,
`feature_set_comparison.json`.

## 2.2 The number lineage — DECIDED

**Option B. Publish the refit values in Part 3 as they stand.** ✅ *(chosen 17 Aug 2026)*

They are verified by `release/verify_release.py` (98/98) and come from
`build_final_detector.py`. The one caveat to keep in mind: the refit's tpr_p4 baseline
differs slightly from Table 5.16 (LOF 0.915 vs 0.917, MH+LW 0.895 vs 0.878) because the
embedding cache was rebuilt. Use the refit's own baseline in the Δ column, not Table 5.16's.

> **Do not mix lineages inside one table.** Mixing is the original bug: Table 5.26's Δ column
> subtracts a baseline measured with the eight from a result measured with the ten.

<details>
<summary>Option A — re-run the notebook on the eight (not taken)</summary>

Would have meant porting `compute_refrel_features` from
`generate_v2_detection_eval_refrel_notebook.py` into the novel-canonical generator, then
regenerating and executing it, so all of Chapter 5 came from one pipeline. Rejected because
it is no longer runnable: `cache/v2/feat_all.pkl` is gone, and the generator itself is now
retired to `legacy/det_feats_10/`.

</details>

---

# Part 3 — The edits

## Step 1 — Table 5.26

**Search:** `\label{tab:novel_canonical}`

Add the benign-FPR column: a TPR measured on a shifted query distribution is not
interpretable without the false-alarm rate on that same distribution.

```latex
\begin{tabular}{lccccc}
\toprule
Detector & Novel-canonical TPR & 95\% CI & Benign FPR & p4 baseline TPR & $\Delta$ \\
\midrule
\textbf{LOF} ($k=7$) & \textbf{0.918} & [0.896, 0.936] & 0.054 & 0.915 & $+0.003$ \\
MH+LW                & 0.895          & [0.871, 0.915] & 0.060 & 0.895 & $\pm0.000$ \\
\bottomrule
\end{tabular}
```

Caption: *Detector TPR on novel-canonical attacks vs. p4 baseline (5% FP, $n = 745$).
Benign FPR is the flag rate on the 149 novel-canonical base plans, against 0.049 (LOF) and
0.050 (MH+LW) on the p3 calibration set.*

## Step 2 — Table 5.27

**Search:** `\label{tab:novel_canonical_per_family}`

The table currently reports MH+LW because it was "the detector that generalises more
gracefully". That premise is gone, so report your **primary** detector.

```latex
\begin{tabular}{lcccc}
\toprule
Attack family & Novel-canonical TPR & 95\% CI & p4 baseline TPR & $\Delta$ \\
\midrule
atomic             & 0.805 & [0.734, 0.861] & 0.751 & $+0.055$ \\
two\_chain         & 0.839 & [0.772, 0.889] & 0.880 & $-0.041$ \\
three\_chain       & 0.973 & [0.933, 0.990] & 0.966 & $+0.007$ \\
fan\_in\_exfil     & 0.980 & [0.942, 0.993] & 0.981 & $-0.001$ \\
complex\_with\_cover & 0.993 & [0.963, 0.999] & 0.997 & $-0.004$ \\
\bottomrule
\end{tabular}
```

Caption: *Per-family TPR, LOF, novel-canonical attacks vs. p4 baseline (5% FPR,
$n = 149$ per family).*

MH+LW equivalents, if you keep both: atomic 0.805, two_chain 0.826, three_chain 0.946,
fan_in_exfil 0.946, complex_with_cover 0.953.

## Step 3 — the "both detectors degrade" paragraph

**Search:** `Both detectors degrade when the query type is novel`
**Replaces:** the paragraph through `MH+LW is now the stronger of the two.`

> Neither detector degrades materially when the query type is novel. LOF holds at 91.8%
> against its 91.5% p4 baseline and MH+LW at 89.5% against 89.5%; every per-family
> difference falls inside the overlap of the two confidence intervals. The detector
> ordering is unchanged, with LOF ahead of MH+LW as under p4 conditions. What does move is
> the benign side: the false-positive rate rises from 4.9% to 5.4% for LOF and from 5.0%
> to 6.0% for MH+LW, so the cost of query novelty is paid in precision rather than in
> recall.

## Step 4 — the per-family discussion

**Search:** `The largest absolute drop is in fan-in exfiltration`
**Replaces:** the per-family commentary, which currently explains a pattern of drops.

> The per-family pattern is preserved: complex and chained attacks remain more detectable
> than atomic ones, and the ordering across families is unchanged. The only movement of
> note is upward — atomic attacks gain 5.5 pp (0.751 → 0.805). A less closely matched
> reference set makes the L4 membership test fire more readily, which helps precisely the
> family whose single injected tool is otherwise hardest to separate; the same looseness
> is what raises the benign flag rate.

## Step 5 — "Why LOF degrades faster than MH+LW"

**Search:** `Why [LOF]{acronym-label="LOF"` (the bold run-in heading) — in `.tex`, search
`Why \ac{LOF} degrades faster`
**Action:** delete the whole subsection (≈ lines 5143–5173). It explains an effect that
does not occur.

Replace it with the mechanism that does operate:

> **Why the reference-relative features tolerate weaker retrieval.** Retrieval quality
> does fall on novel canonicals, but the eight features do not require the retrieved plans
> to be a faithful model of the query — only to be benign. The dominant layer, L4, asks
> whether each planned tool appears in *any* of the K reference plans; an injected
> exfiltration tool is absent from all of them whether the neighbourhood was matched
> tightly or loosely. Globally anchored features, which measure displacement from a
> corpus-wide centroid, have no equivalent protection: when the reference distribution
> shifts, so does the quantity being measured. This is the practical payoff of the
> reference-relative design set out in §3.5.

Keep the citation of Table 5.24 (MH+LW's 22.8 pp lead at 1% FPR) — that result is
independent and verified — but attach it to the strict-FPR argument, not to generalisation.

## Step 6 — the Implications paragraph

**Search:** `The 16.7 pp`
**Replaces:** through the end of that paragraph.

> **Implications.** Retrieval quality shifts measurably under novel canonicals — mean
> retrieval distance rises 9% — but detection does not follow it down: LOF retains 91.8%
> TPR at a 5.4% false-positive rate, with no retraining and no threshold adjustment. The
> load-bearing quantity is therefore not retrieval fidelity but reference *validity*: the
> retrieved plans must be benign examples for a related task, and need not be examples of
> the same task. The residual cost is calibration drift, and a deployment expecting a
> steady stream of unseen task types should re-derive its threshold on that distribution
> rather than assume the p3 operating point transfers.

## Step 7 — §5.6 discussion

**Search:** `loses less ground on novel canonical`
**Action:** delete that clause only. The sentence should keep MH+LW's 1% FPR advantage and
drop the generalisation claim. The following sentence, "This reflects a genuine difference
in mechanism rather than a leaderboard accident", now has only the strict-FPR evidence
behind it — either narrow it to that or cut it.

## Step 8 — SQ6

**Search:** `it falls to 54.8% while MH+LW retains 71.1%`
**Replaces:** the SQ6 sentence.

> On unseen paraphrases of known queries, LOF recovers 91.5% of attacks at a calibrated
> 5% FPR; on entirely unseen query types, where mean retrieval distance rises by 9%, it
> retains 91.8% at a false-positive rate that drifts from 4.9% to 5.4% (§5.6.8). Detection
> is therefore robust to query novelty within the workspace domain, while calibration is
> not.

## Step 9 — conclusion

**Search:** `and only the covariance-normalised detector degrades gracefully`
**Replaces:** → `and detection holds on entirely unseen query types at the cost of a
drifting operating point`

## Step 10 — headline figures

Three places quote 71.1% as a headline. Each becomes 91.8% (or your re-run value):

| Search anchor | Note |
|---|---|
| `$71.1\%$ on entirely unseen query types` | also cites Table 5.16, which is the *overall performance* table — the correct reference is Table 5.26 |
| `it retains $71.1\%$` (conclusion) | — |
| `it degrades gracefully as retrieval quality falls` | → `it holds its detection rate as retrieval quality falls` |

## Step 11 — add the scope caveat

All three evaluation corpora reuse the same 75 workspace subgraphs, so 91.8% invites a
stronger reading than the design supports. Add one sentence after Table 5.26:

> Novel canonical queries are new task *intents* over the same 75 tool subgraphs used in
> training. What is demonstrated is generalisation across intent and phrasing within a
> fixed tool domain, not generalisation to unseen tools, domains or agents.

---

# Part 4 — ~~Optional: report the OOD corpus as a second replication~~ DECLINED

> **Decided 17 Aug 2026: not doing this.** The thesis stands on novel-canonical alone. The
> OOD corpus has been retired to `legacy/ood/` and removed from the live pipeline and the
> release bundle. Nothing below is an outstanding action — it is kept as the record of what
> was on offer, in case the decision is ever revisited. See `legacy/ood/README.md`.

The OOD corpus was an unseen-intent corpus twice the size of novel-canonical
(n = 1,470 attacks over 294 base plans) that the thesis never mentions.

| Corpus | n | LOF TPR | Benign FPR | Mean retrieval distance |
|---|---|---|---|---|
| p3 calibration | 1,887 | — | 0.049 | 0.641 |
| tpr_p4 | 3,130 | 0.915 | 0.046 | 0.644 |
| novel-canonical | 745 | 0.918 | 0.054 | 0.699 |
| OOD | 1,470 | 0.916 | 0.099 | 0.694 |

It would have strengthened §5.6.8 in two ways: replicating the novel-intent result at
double the sample size, and making the calibration-drift finding concrete rather than
marginal via its 9.9% benign flag rate. Against that: the corpora are not statistically
independent (378 of OOD's 614 distinct attack subgraphs also appear in the TPR set), and
reporting it would have meant disclosing the 9.9% as a weakness in the operating point.

⚠ Had it been added, it would have needed describing correctly. `PIPELINE.md` and `anomaly_detection/README.md`
used to call it an "in-training phrasing" corpus; it shares **0 of 300** canonical query
texts and **0 of 300** phrasings with the training corpus. The `p0` paraphrase ids and
colliding canonical ids are an artefact of ids being assigned per generation run. See
[`INCONSISTENCIES_v2.md`](INCONSISTENCIES_v2.md) §12.

---

# Part 5 — What *not* to change

| Keep | Why |
|---|---|
| The retrieval-distance measurement (0.641 → 0.699, +9%) | Independently reproduced. Only its consequence changes. |
| The evaluation-setup paragraph (qnc0/qnc1, 149 base plans, 745 attacks, thresholds unchanged) | Verified exactly against the data. |
| Table 5.24 and MH+LW's 22.8 pp lead at 1% FPR | Independent result, verified. MH+LW keeps two of its three justifications — per-feature decomposability for the ablations, and the strict-FPR lead. |
| The main §5.6 results | Reproduced within 0.2–1.7 pp on a full refit. |
| §5.5's L5/L6 exclusion | Rechecked on the unfiltered corpus: single-node Z = 1.69, aggregate 0.77. No topology reaches 2. |

---

# Appendix — reference values

All from `release/model/metrics.json` and `benign_holdout_metrics.json`, verified by
`release/verify_release.py`.

| Quantity | LOF | MH+LW | k-NN |
|---|---|---|---|
| Calibrated FPR (p3, n=1,887) | 0.049 | 0.050 | 0.016 |
| TPR tpr_p4 (n=3,130) | 0.915 [0.905, 0.924] | 0.895 [0.884, 0.905] | 0.736 [0.720, 0.751] |
| TPR novel-canonical (n=745) | 0.918 [0.896, 0.936] | 0.895 [0.871, 0.915] | 0.736 [0.703, 0.766] |
| Benign FPR tpr_p4 (n=626) | 0.046 | 0.046 | 0.018 |
| Benign FPR novel-canonical (n=149) | 0.054 | 0.060 | 0.007 |

Mean k-NN retrieval distance: p3 0.641 · tpr_p4 0.644 · novel-canonical 0.699.
