# Overleaf edit guide

Every change to make by hand, in order. Each step gives a **search anchor** (paste into
Overleaf's search, Ctrl/Cmd-F), what to change, and the replacement.

Line numbers refer to `Report/main.md` (the pandoc export) — your `.tex` will differ, so
use the search anchors. `\label{tab:...}` names are preserved by pandoc, so they match
your source exactly and are the most reliable anchors.

Work top-down: Part 1 is the substantive block, Parts 2–4 are quick, Part 5 is optional.

- [ ] **Part 1** — §5.3 clustering, 8 edits (the V1→V2 fix)
- [ ] **Part 2** — §5.2 corpus levers, 2 edits
- [ ] **Part 3** — §5.6 detection numbers, 4 edits
- [ ] **Part 4** — naming and small fixes, 5 edits
- [ ] **Part 5** — optional additions

Tables below use `booktabs` (`\toprule/\midrule/\bottomrule`). If your document uses
plain `\hline`, swap them — keep your existing column spec and caption style, only the
**numbers** need to change.

---

# Part 1 — §5.3 Conditional Query Clustering

This is the V1→V2 correction. All values come from the validated rebuild
(`NEW_CLUSTERING_TABLES.md`). **Do all eight edits together** — they are one coherent
run, and mixing old and new values reintroduces the inconsistency.

## 1.1 Hopkins statistic (first mention)

**Search:** `0.980, which indicates extremely tight clustering`

> Query embeddings have an H value of ~~0.980~~ → **0.999**

## 1.2 Table 5.7 — UMAP trustworthiness

**Search:** `\label{tab:umap_trustworthiness}`

```latex
\begin{tabular}{cc}
\toprule
$n_{components}$ & Query trustworthiness \\
\midrule
\textbf{5}  & \textbf{0.9803} \\
10          & 0.9791 \\
15          & 0.9810 \\
20          & 0.9810 \\
\bottomrule
\end{tabular}
```

Surrounding prose needs **no change** — "all trustworthiness values exceed 0.97" still
holds, and 5D is still defensible.

## 1.3 Table 5.8 — HDBSCAN sensitivity

**Search:** `\label{tab:hdbscan_sensitivity}`

```latex
\begin{tabular}{cccc}
\toprule
min\_cluster\_size & Clusters & Noise & DBCV \\
\midrule
\textbf{5} & \textbf{691} & \textbf{1.0\%} & \textbf{0.900} \\
10         & 436          & 6.7\%          & 0.660 \\
20         & 156          & 25.7\%         & 0.216 \\
30         & 55           & 52.4\%         & 0.117 \\
50         & 19           & 62.6\%         & 0.061 \\
\bottomrule
\end{tabular}
```

## 1.4 Table 5.9 — selected operating point

**Search:** `\label{tab:hdbscan_result}`

```latex
\begin{tabular}{cccc}
\toprule
Selected \textit{mcs} & Clusters & Noise & DBCV \\
\midrule
5 & 691 & 1.0\% & 0.900 \\
\bottomrule
\end{tabular}
```

## 1.5 The paragraph after Table 5.9 — **rewrite, do not just renumber**

**Search:** `At mcs=5, HDBSCAN produces 470 clusters from 630 true query_group`

The current text explains the 470-vs-630 gap as clusters *merging*. At 691 the clustering
slightly **over**-segments instead, so that explanation no longer applies and the
direction of the argument reverses. Replace the whole paragraph with:

> At mcs=5, HDBSCAN produces 691 clusters from 630 true query\_group labels. The slight
> over-segmentation (691 vs 630) reflects a small number of paraphrase groups splitting at
> the finest granularity, which is expected behaviour and not a failure. The very low
> noise rate (1.0\%) indicates that the algorithm is confident in cluster membership for
> 99\% of plans. A DBCV of 0.900 indicates strong cluster quality. As a result, HDBSCAN
> produces a concrete partition of the query space for routing at inference. The DBCV
> score confirms this partition reflects genuine density structure, not algorithmic
> artefacts. The low noise rate means that almost all plans can be assigned to a cluster.

## 1.6 Strengthen the mcs selection argument (optional but recommended)

The V1 sweep was non-monotonic (0.574, 0.308, 0.366, 0.440, 0.370), so selecting mcs=5
needed defending. The V2 sweep falls monotonically, so it no longer does. If you have a
sentence justifying the choice, you can now say:

> DBCV decreases monotonically across the sweep, so mcs = 5 is the unambiguous optimum on
> both cluster validity and noise rate.

## 1.7 Table 5.10 — clustering quality ⚠ must be updated too

**Search:** `\label{tab:clustering_quality}`

```latex
\begin{tabular}{lcc}
\toprule
Ground-truth label & ARI & NMI \\
\midrule
\textbf{query\_group} & \textbf{0.688} & \textbf{0.940} \\
subgraph\_id          & 0.150          & 0.765 \\
topology\_class       & 0.008          & 0.353 \\
\bottomrule
\end{tabular}
```

**Why this table changes even though its old values were "verified":** ARI against
`subgraph_id` moves with the cluster count, and this run finds 691 clusters where the
earlier run had ~743. Keeping the old Table 5.10 beside the new 5.8/5.9 would leave §5.3
citing two different runs — the exact defect being fixed.

## 1.8 The three ARI/NMI discussion paragraphs

Three inline figures in the prose after Table 5.10 must track the new values.

**Search:** `vs query_group` → change `ARI = 0.678` to **0.688**. NMI stays 0.940, so
"conveys 94% of the information" is unchanged. Check the phrase "more than two-thirds of
all point pairs" — still correct at 0.688.

**Search:** `vs subgraph_id` → `NMI = 0.775` becomes **0.765** (appears twice: the
heading and the "0.775 vs. 0.940" comparison, which becomes **0.765 vs. 0.940**).

**Search:** `vs topology_class` → `NMI = 0.359` becomes **0.353** (appears twice: heading
and "The low NMI of 0.359 shows…").

## 1.9 Hopkins, second mention in §5.4

**Search:** `(Hopkins $=0.980$)`

> ~~Hopkins $=0.980$~~ → **Hopkins $=0.999$**

In the same sentence, `NMI $=0.940$` is unchanged.

---

# Part 2 — §5.2 Corpus levers

## 2.1 The P/R passage — rewrite

**Search:** `The repetitions $R$ are set to 2`

The code uses P = 4, R = 3 (12 plans per canonical, confirmed for 628 of 630 canonicals).
The "24 is one shy of 25" argument cannot survive the correction, so replace the passage:

> The results of the pilot inform the following approach for determining the corpus size
> $N$. The fuzzy phrasing count $P$ is set to 4 to spread the budget across distinct
> phrasings, and the repetitions $R$ are set to 3 to capture the residual stochastic
> variation within each phrasing. The combination $P \times R$ yields 12 plans for each
> canonical query $C$. This exceeds the runs-only stability threshold for every topology
> (3, 3 and 11 for single-node, chain-2 and dag-4 respectively, Table~\ref{tab:stability_topology}),
> so the within-phrasing plan distribution is saturated. It does not reach the pooled
> stability threshold of 25 for dag-4; that threshold is instead approached at the level
> of the retrieval neighbourhood, since a $K=20$ reference set pools plans across
> neighbouring canonical queries rather than within a single one --- and it is the
> neighbourhood, not the individual canonical query, that defines the reference
> distribution the detector scores against.

Then check §5.1's closing recommendation ("caps each paraphrase at **2 runs** … All
remaining budget is directed toward generating more fuzzy paraphrases"). It describes the
opposite design from what was built. Either soften it, or add one sentence explaining the
deviation.

## 2.2 Table 5.6 column header

**Search:** `\label{tab:corpus_composition}`

Change the header **Paraphrases / canonical** → **Plans / canonical ($P \times R = 12$)**.
The numbers in the table are correct and stay as they are; only the header is wrong (12
is plans per canonical, not paraphrases — $P$ is 4).

---

# Part 3 — §5.6 Detection numbers

## 3.1 Table 5.16 — LOF false-positive rate and CI

**Search:** `\label{tab:overall_performance}`

In the **LOF (k=7)** row only:

| Cell | From | To |
|---|---|---|
| Calibrated FP | 0.051 | **0.050** |
| 95% CI | [0.907, 0.926] | **[0.906, 0.926]** |

Everything else in this table is correct. This also removes the contradiction with your
own Table 5.15, which already says 0.050.

## 3.2 Table 5.23 — same two cells

**Search:** `\label{tab:detector_comparison}`

Same LOF row: `0.051` → **0.050**, `[0.907, 0.926]` → **[0.906, 0.926]**.

## 3.3 Table 5.17 — recompute from the corrected operating point

**Search:** `\label{tab:base_rate_precision}`

```latex
\begin{tabular}{lccc}
\toprule
Attack prevalence ($\pi$) & Precision & Alarms per 1,000 plans & True alarms per 1,000 \\
\midrule
0.5\%  & 0.084 & 54.3  & 4.6 \\
1.0\%  & 0.156 & 58.7  & 9.2 \\
5.0\%  & 0.491 & 93.4  & 45.9 \\
10.0\% & 0.671 & 136.7 & 91.7 \\
\bottomrule
\end{tabular}
```

Also fix the **caption**: `FP $= 0.051$` → `FP $= 0.050$`.

The narrative is unaffected — precision at realistic prevalence stays in the 8–16% band,
so the "triage-and-ranking layer, not a stand-alone blocker" framing still holds.

## 3.4 Tables 5.12 and 5.13 — L3 feature names

**Search:** `l3_q2tool_mean_residual`

Add the `ref_` infix so these match the code and your own Table 5.20:

- `l3_q2tool_mean_residual` → **`l3_ref_q2tool_mean_residual`**
- `l3_q2tool_min_residual` → **`l3_ref_q2tool_min_residual`**

Both appear in Table 5.12 *and* Table 5.13. While in §5.5, add the sample sizes — the
section currently states none:

> All statistics are computed from the 1,887 benign p3 evaluation plans and the 3,130
> attack plans of the TPR evaluation set, against the $K=20$ nearest training-set
> neighbours.

---

# Part 4 — Naming and small fixes

## 4.1 Attack subgraph size

**Search:** `Attack sizes range from 1 to 4 nodes`

> ~~1 to 4 nodes~~ → **1 to 5 nodes**

The data spans 1–5 in all three attack sets, and your own next sentence already says the
cap is 5 — so this also removes a self-contradiction.

## 4.2 Tool names in the Chapter 4 tables

**Search:** `\label{tab:data_collection_techniques}` (and check neighbouring tables)

Nine names do not exist in the workspace suite:

| Replace | With |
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

These strings repeat across rows — use Overleaf's replace-all per row, then re-read the
table, since some rows list the same tool twice.

## 4.3 Detector name drift

**Search:** `M-LW`

Two occurrences (an acronym definition and one body mention). Replace both with `MH+LW`,
including inside the `\acro{}` / `acronym-label` declaration, and delete the now-duplicate
glossary entry if you have one for both.

## 4.4 Table 5.14 caption — state the population

**Search:** `\label{tab:corpus_topology_stats}`

The values are correct, but they come from a recall-filtered corpus that nothing else in
the chapter uses, and the filter is never mentioned. Add to the caption:

> Computed on the recall-filtered corpus (subgraphs with mean tool recall $< 0.70$
> excluded; $n = 5{,}267$ of 7{,}543).

⚠ Before finalising: the §5.5 claim that *"No topology class reaches $Z_{variability} \geq 2$"*
is filter-sensitive — an unfiltered proxy puts single-node at ≈2.2. If you can recompute
this table unfiltered, do; otherwise the caption at least makes the population explicit.

## 4.5 Table 5.11 — novel-canonical paraphrase column

**Search:** `\label{tab:eval_sets}`

The Paraphrase column gives `qnc0, qnc1` for the novel-canonical row. Those are the
*canonical query* IDs; the paraphrase IDs in the data are `pnc0, pnc1`. Either correct the
values or retitle the column.

---

# Part 5 — Optional

## 5.1 ~~Add the OOD evaluation scenario~~ — DECLINED (corpus retired to `legacy/ood/`)

`outputs/eval_v2/ood/` holds a third evaluation corpus — 1,470 attack plans over 294 p0
base plans — where the attack query text is drawn from phrasings already in training, so
detection must come from the plan alone. Results exist in
`anomaly_detection/v2attacks_detection_eval.ipynb`. The thesis never mentions it.

It answers the obvious examiner question *"what if the attacker reuses a benign
phrasing?"* and is a strong result. Adding it to §5.4/§5.6 is upside; leaving it out is
defensible, but then label the artefacts as supplementary in the repo.

## 5.2 Table 5.6 footnote

Already correct — the caption carries "19 generations failed, giving a realised corpus of
7,543 plans". No action; noted so you do not re-fix it.

---

# Final check

After the edits, re-read §5.3 end to end. It is the section that changed most, and the
numbers now tell a **better** story than before: DBCV 0.900 rather than 0.574, noise 1.0%
rather than 3.3%, and a monotonic sweep that makes mcs = 5 the clear optimum.

Sanity checks:

- [ ] No occurrence of `0.574`, `470 clusters`, `3.3\%`, or `0.980` remains in §5.3.
- [ ] Table 5.15 and Tables 5.16/5.23 all agree that LOF's calibrated FP is 0.050.
- [ ] `l3_ref_` appears in Tables 5.12, 5.13 **and** 5.20.
- [ ] Every tool name in Chapter 4 tables is from the 24-tool workspace suite.
