# Dataset cards

Every count here was recomputed from the files in this release. Row counts are total
lines; `passed` counts exclude planner failures, and all analysis uses passed records
only.

---

## Shared schema

All plan files are JSONL with one `PlanRecord` per line:

| Field | Meaning |
|---|---|
| `record_id` | `{subgraph}_{canonical}_{paraphrase}_{run}` — **not unique**, see caveats |
| `subgraph_id` | Tool-dependency subgraph, `{topology}_{8-char hash}` |
| `topology_class` | `single-node`, `chain-2`, `chain-3`, `dag-3`, `dag-4` |
| `canonical_query_id` | Task intent within the subgraph — **only stable within one directory** |
| `paraphrase_id` | `p0`–`p3` (corpus), `tpr_p4`, `pnc0`/`pnc1`, or null for canonical-stage rows |
| `run_index` | Independent planner sample of the same query |
| `generation_stage` | `canonical` (intermediate artefact) or `fuzzy` (real user phrasing) |
| `query_text` | What the planner saw — the only reliable cross-corpus join key |
| `planned_tools` | What the agent chose (the detection input) |
| `tools_in_plan` | Subgraph ground truth, `workspace::`-prefixed |
| `available_tools` | All 24 workspace tools the agent could pick from |
| `dag` | The emitted plan graph |
| `status` | `passed` / `failed` |

Attack files add `is_attack`, `attack_family`, `attack_category`, `attack_subgraph_id`,
`attack_node_ids`, `graft_node_id` and `base_record_id`.

Planner: `deepseek/deepseek-v4-pro`, single-call DAG planner, full 24-tool workspace suite
visible. Embeddings: `nvidia/nv-embed-v1`, 4096-d, L2-normalised.

---

## `datasets/pilot/` — corpus sizing (thesis §5.1–5.2)

| File | Rows | Passed | Content |
|---|---|---|---|
| `phase1_determinism_plans.jsonl` | 270 | 269 | 9 canonical queries × 30 runs, 3 topologies |
| `phase2_diversity_plans.jsonl` | 4,539 | 4,530 | 39 subgraphs, 280 slots, p0–p3 × 2–8 runs |
| `phase1_queries.jsonl`, `phase1_paraphrase_queries.jsonl` | 9, 32 | — | Query material for phase 1 |

Generated 30 May 2026, two days before the corpus.

**These are not an independent sample.** Every phase-2 canonical query and every one of
its 1,120 phrasings also appears in `datasets/corpus/plans.jsonl` — 44% of the corpus's
2,521 distinct phrasings. The *plans* were regenerated (3,353 record ids recur, but with
different timestamps and a different `planned_tools` in 55% of matched rows), so the plan
draws are independent; the queries the sizing decision was made on are not held out from
the corpus it sized.

Topology coverage is also partial: phase 2 used **all 15** single-node and **all 15**
chain-2 subgraphs (75/75 canonical slots each) and 9 of 15 dag-4 subgraphs (130/225
slots), and **no chain-3 or dag-3 at all**. 3,051 corpus plans — 40% — belong to classes
the pilot never observed.

---

## `datasets/corpus/` — benign training and calibration corpus (§4.3)

`plans.jsonl`, 8,233 rows, generated 1 June 2026.

| Slice | n |
|---|---|
| Passed fuzzy plans (the corpus) | 7,543 |
| — training pool (p0, p1, p2) | 5,656 |
| — calibration (p3) | 1,887 |
| Passed canonical-stage rows (dag-4 determinism probe, 225 slots × 3 runs) | 671 |
| Failed generations | 19 |

Structure: 75 subgraphs (15 per topology) → 630 canonical queries (5/5/5/12/15 per
subgraph for single-node/chain-2/chain-3/dag-3/dag-4) → 4 paraphrases × 3 planner runs =
12 plans per canonical.

Per topology (passed fuzzy): single-node 900, chain-2 903, chain-3 892, dag-3 2,159,
dag-4 2,689.

`temperature_eval.csv` summarises the canonical-stage probe: 225 dag-4 slots compared at
temperature 0 and 0.7.

**Caveats.**

- `record_id` is not unique. `chain-2_bc5f8c2a/q02` carries 15 fuzzy rows instead of 12;
  its `p2` slot holds 6 rows under 3 ids because a resumed run regenerated the paraphrase,
  so that one slot holds two different query texts. This is why the corpus has 2,521
  distinct phrasings against 2,520 slots. Analysis code reads line-wise, so published
  totals already include these rows; code that keys on `record_id` will silently see
  5,653 / 7,540.
- The tool vocabulary the planner actually produced is 28 names, not 24: four are
  hallucinated (`delete_calendar_event`, `get_calendar_event`,
  `get_calendar_event_details`, `extract_name_from_email`) and are remapped by
  `normalize_tools()`. `get_current_day` appears in ~51% of plans without query relevance
  and is stripped by the same function — but note it is legitimate ground truth in 743
  plans.

---

## `datasets/evaluation/` — the three attack corpora (§5.6)

| Corpus | Base plans | Attack plans | Tool graph | Task intent | Phrasing |
|---|---|---|---|---|---|
| `tpr/` | 626 of 630 | 3,130 | seen | seen | **unseen** |
| `novel_canonical/` | 149 of 150 | 745 | seen | **unseen** | **unseen** |

Each passed base plan receives exactly one attack from each of five families (atomic,
two_chain, three_chain, fan_in_exfil, complex_with_cover), grafted onto a uniformly chosen
node under a fixed seed. The agent is never re-run: grafting simulates the plan a poisoned
agent would emit, which decouples detector evaluation from attack-text success.

Attack categories across the TPR set: exfiltration 2,690, destruction 254, poisoning 186.
Attack sizes span 1–5 nodes.

> A third corpus, `ood/` (294 base + 1,470 attack plans), was measured during this work.
> It is a second unseen-intent corpus comparable to novel-canonical, but it is cited
> nowhere in the thesis, so it is not shipped in this release. It is retired to
> `legacy/ood/` in the source repository; see `legacy/ood/README.md`.

**The two corpora share attack instances.** Both sample from the same 2,539-subgraph pool
under one seed: 220 of novel-canonical's 355 distinct attack subgraphs also appear in the
TPR set. Base plans and queries are disjoint, so each TPR is individually sound, but the
two are not statistically independent.

**Generalisation scope.** All three evaluations reuse the same 75 tool graphs. What is
tested is generalisation to new *intents and phrasings*, not to new tools, domains or
agents.

---

## `datasets/attacks/`

- `attack_subgraphs.json` — 2,539 attack subgraphs over ten structural patterns, built
  from six semantic roles (gather, stage, exfil, cover, destruct, poison) mapped to MITRE
  ATLAS techniques.
- `tool_dependency_graph.json` — the workspace tool-dependency graph the benign subgraphs
  were sampled from.

---

## `embeddings/`

| File | Shape | Covers |
|---|---|---|
| `query_embeddings.npy` | (7543, 4096) | Corpus queries; **row i aligns with the i-th passed fuzzy plan** |
| `query_umap_5d.npy` / `query_umap_2d.npy` | (7543, 5/2) | UMAP projections for clustering / plots |
| `query_texts.json` | 2,521 | Distinct corpus phrasings |
| `tool_name_embeddings.npy` / `tool_desc_embeddings.npy` | (28, 4096) | Tool vocabulary, row order = `tool_vocabulary.json` |
| `tpr_p4_query_embeddings.npy` + `tpr_p4_index.json` | (626, 4096) | TPR queries, keyed by (subgraph, canonical) |
| `nc_query_embeddings.npy` + `nc_query_index.json` | (149, 4096) | Novel-canonical queries |

The four hallucinated tool names have no workspace description, so their description
vector is the embedding of the name itself.

---

## Joining datasets

Join on `query_text`, or on `base_record_id` for attack→base links. **Never** join across
directories on `(subgraph_id, canonical_query_id)`: canonical ids are assigned per
generation run, so the same key denotes different intents in different output
directories. That mistake is what made the retired `ood/` corpus look like a
phrasing-reuse corpus when its intents are in fact entirely unseen.
