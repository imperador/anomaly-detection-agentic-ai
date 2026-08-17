# Plan-Level Anomaly Detection for Tool-Poisoning Attacks

Code artefact accompanying the master's thesis

> **Using Anomaly Detection based Approaches to Improve Agent Resiliency against
> Prompt Injection** — Max de Leeuw, Jheronimus Academy of Data Science / Eindhoven
> University of Technology, August 2026.

This repository is a research fork of [AgentDojo](https://github.com/ethz-spylab/agentdojo)
extended with everything needed to reproduce the thesis: a tool-dependency-graph query
generation pipeline, a plan-then-act planning agent, a graph-based attack corpus, and a
conditional (reference-relative) anomaly detector for agent plans.

**The one-paragraph idea.** A plan-then-act agent first emits an execution plan — a DAG
of intended tool calls — before touching any tool. Tool-poisoning attacks (malicious
instructions hidden in MCP tool metadata) corrupt that plan *before execution begins*.
This work inserts a gatekeeper between planning and acting: each plan is scored against
the benign plans previously observed for *semantically similar user queries* (K=20
nearest by query embedding), using eight reference-relative features. On unseen
paraphrase attacks the primary LOF detector recovers **91.5% of attacks at a calibrated
4.9% FPR**, and holds 91.8% on entirely novel task intents without retraining, at the
cost of a benign flag rate that rises from 4.6% to 5.4%.

---

## Repository map — where each thesis chapter lives

| Thesis chapter | Repository location |
|---|---|
| §3.2 Plan–evaluate–act architecture, planner | `src/agentdojo/agent_pipeline/dag_planner.py` (single-call IPIGuard-style DAG planner), `dag_validation.py`, `few_shot_examples.py` |
| §3.5 Feature engineering (L1–L6, DET_FEATS_V2) | `anomaly_detection/feature_extraction.py` |
| §4.1–4.3 Benign corpus pipeline (subgraph sampling → back-generation → planning) | `benign_query_generation/` (`tool_graph/`, `query_generation/`, `plan_generation/`) |
| §4.4 Attack generation (MITRE ATLAS subgraph grafts) | `attack_graph_generation/`, `scripts/generate_eval_v2_attacks.py` |
| §4.4.2 Manual TPA validation (3 hand-crafted attacks) | `experiments/tool_poisoning/` |
| §5.1–5.2 Pilot study & corpus sizing | `benign_query_generation/pilot_v2/`, results in `outputs/pilot_v2/` |
| §5.3 Conditional query clustering (Hopkins, UMAP, HDBSCAN, ARI/NMI) | `anomaly_detection/v2_corpus_validation.ipynb`, `v2_cluster_structure.ipynb`, `v2_clustering_evaluation.ipynb` |
| §5.5 Feature analysis & L5/L6 exclusion | `anomaly_detection/v2_feature_stability.ipynb`, `v2_metrics_extended.ipynb`, `compute_table_5_13.py` |
| §5.6 Detection results, ablations, novel-canonical generalisation | `anomaly_detection/v2_detection_eval_refrel.ipynb`, `v2attacks_detection_eval.ipynb`, `v2_layer_ablation.ipynb`, `build_final_detector.py` |
| Generated corpora (benign, attack, eval) | `outputs/run2/`, `outputs/eval_v2/`, `attack_graph_generation/outputs/` |
| Packaged datasets + fitted detector + model card | `release/` — self-contained, checksummed, re-measured |
| Superseded v1 material (constrained-agent runs) | `legacy/` — kept for provenance, **not** used in any thesis result |

Detailed documentation:

- **[`PIPELINE.md`](PIPELINE.md)** — end-to-end account of how every corpus was built
  (the best starting point for a reader who wants the full data lineage).
- **[`anomaly_detection/README.md`](anomaly_detection/README.md)** — detector
  architecture, feature reference, results, and notebook guide.
- **[`benign_query_generation/README.md`](benign_query_generation/README.md)** — query
  generation modules (tool graph, back-generation, planning, pilot).
- **[`attack_graph_generation/README.md`](attack_graph_generation/README.md)** — attack
  template catalogue and corpus generator.
- **[`docs/suite_reference.md`](docs/suite_reference.md)** — all tools and user tasks
  per AgentDojo suite.

---

## The pipeline at a glance

```
             ┌──────────────────────────  BENIGN TRACK  ─────────────────────────┐
             │                                                                   │
 Workspace   │  GraphSampler          BackGen (Stage 1+2)        DAG planner     │
 tool graph ─┼─► 75 subgraphs ──► 630 canonical queries ──► 2,520 fuzzy      ────┼─► 7,543 benign
 (24 tools)  │  (15 × 5 topology     (5/5/5/12/15 per        queries (p0–p3)     │   plans
             │   classes, seed 42)    subgraph)               × 3 planner runs   │   (outputs/run2)
             │                                                                   │
             └───────────────────────────────────────────────────────────────────┘
             ┌──────────────────────────  ATTACK TRACK  ─────────────────────────┐
             │                                                                   │
 MITRE ATLAS │  attack templates ──► 2,539 attack subgraphs ──► grafted onto     │
 techniques ─┼─► (6 roles, 5          (1–5 nodes)               held-out base ───┼─► 3,130 TPR +
             │   structural                                     plans (tpr_p4)   │   745 novel-canonical
             │   families)                                                       │   attack plans
             └───────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
              Detector: embed query (nv-embed-v1) → retrieve K=20 nearest benign
              plans → 8 reference-relative features → LOF / M-LW score → flag if
              score > 95th percentile of p3 calibration scores (nominal 5% FPR)
```

Corpus splits (all verified against `outputs/run2/plans.jsonl`):

| Set | Paraphrases | n | Role |
|---|---|---|---|
| Training pool | p0, p1, p2 | 5,656 | Reference corpus for k-NN retrieval and detector fitting |
| Calibration | p3 | 1,887 | Threshold calibration (95th percentile → 5% FPR) |
| TPR evaluation | tpr_p4 | 3,130 attacks | Unseen-paraphrase attack detection (626 per family) |
| Novel-canonical | pnc0, pnc1 | 745 attacks | Generalisation to unseen task intents (149 per family) |

---

## Headline results

Primary detector: **LOF (k=7)** over the 8-feature reference-relative vector, K=20
retrieval, threshold at nominal 5% FPR. Full tables and confidence intervals in thesis
§5.6 and `anomaly_detection/README.md`.

| Detector | Calibrated FPR | Overall TPR (n=3,130) |
|---|---|---|
| **LOF (k=7)** | 0.049 | **0.915** [0.905, 0.924] |
| Mahalanobis + Ledoit-Wolf (M-LW) | 0.050 | 0.895 [0.884, 0.905] |
| k-NN (k=5) | 0.016 (miscalibrated) | 0.736 [0.720, 0.751] |

Per attack family (LOF): atomic 75.1% · two-chain 88.0% · three-chain 96.7% ·
fan-in-exfil 98.1% · complex-with-cover 99.7%. Detectability *increases* with attack
footprint — the inverse of content-level filtering, and the thesis's central finding.

Generalisation to novel task intents (n=745, thresholds unchanged): LOF holds at **91.8%**
while the benign flag rate rises from 4.6% to 5.4%. Retrieval quality does degrade — mean
retrieval distance 0.641 → 0.699 — but the reference-relative features tolerate it. The
thesis reports a collapse to 54.8% here; that figure comes from the superseded
globally-anchored feature set, not from this detector — which is why that feature set is
now retired to [`legacy/det_feats_10/`](legacy/det_feats_10/). Evidence:
[`release/docs/CORRECTIONS.md`](release/docs/CORRECTIONS.md).

---

## Setup

```bash
# Install all dependencies (uv-managed)
uv sync --dev --no-lock

# With LLM provider extras (Anthropic / Cohere / Google / vLLM)
uv sync --dev --all-extras --no-lock
```

API keys: plan generation and query generation call models through OpenRouter
(`OPENROUTER_API_KEY`); the inherited MCP-Bench synthesis modules also support Azure
OpenAI (`AZURE_OPENAI_API_KEY`/`AZURE_OPENAI_ENDPOINT`). Embeddings use
`nvidia/nv-embed-v1`, called through the NVIDIA NIM hosted endpoint
(`NVIDIA_NIM_API_KEY`); `util_scripts/run_vllm.sh` serves the same model locally if you
prefer a GPU to an API key.

The generated corpora are committed, but **`anomaly_detection/cache/` is gitignored**, so
a fresh clone has no embeddings and cannot run the detection or clustering notebooks until
they are rebuilt:

```bash
python verification/rebuild_query_embeddings.py      # 7,543 corpus queries
python anomaly_detection/rebuild_embedding_cache.py  # tools + evaluation queries
```

Both need `NVIDIA_NIM_API_KEY`; together they are ~2,700 short texts, well inside the free
tier, and reproduce the original vectors to cosine 0.99997. Alternatively, take the
complete cache from [`release/embeddings/`](release/README.md), which is shipped with this
repository.

---

## Reproducing the thesis results

Step 0–3 regenerate data and are optional (artefacts are committed). Step 4 reproduces
the reported numbers from the committed data.

```bash
# 0. (Optional) Rebuild the workspace tool dependency graph
uv run python benign_query_generation/tool_graph/build_resource_edges.py

# 1. (Optional) Regenerate queries: sample subgraphs, then back-generate canonical + fuzzy
python -m benign_query_generation.query_generation.run \
    --output-dir outputs/run2 --sample-only            # writes sample_plan.json, no LLM calls
python -m benign_query_generation.query_generation.run \
    --output-dir outputs/run2 --model deepseek/deepseek-v4-pro --concurrency 8

# 2. (Optional) Regenerate benign plans (single-call IPIGuard planner, full tool suite)
python -m benign_query_generation.plan_generation.run \
    --output-dir outputs/run2 --model deepseek/deepseek-v4-pro --concurrency 5

# 3. (Optional) Regenerate the attack corpora
python attack_graph_generation/run.py                       # 2,539 attack subgraphs
python -m benign_query_generation.query_generation.generate_tpr_queries        # tpr_p4
python -m benign_query_generation.query_generation.generate_novel_canonical_queries
python scripts/generate_eval_v2_attacks.py --seed 42        # graft attacks onto base plans

# 4. Reproduce detection results (needs the embedding cache; no LLM calls)
python anomaly_detection/build_final_detector.py            # fit, calibrate, score every corpus
python anomaly_detection/eval_benign_holdouts.py            # benign FPR per corpus
python anomaly_detection/generate_v2_detection_eval_refrel_notebook.py
python anomaly_detection/fix_notebook_strings.py
jupyter nbconvert --to notebook --execute \
    anomaly_detection/v2_detection_eval_refrel.ipynb --output-dir anomaly_detection
jupyter nbconvert --to notebook --execute \
    anomaly_detection/v2_layer_ablation.ipynb --output-dir anomaly_detection
```

Novel-canonical generalisation is measured by `anomaly_detection/build_final_detector.py`
(above), not by a notebook: the old `novel_canonical_eval.ipynb` scored with the superseded
ten and is retired to [`legacy/det_feats_10/`](legacy/det_feats_10/).

The pilot study (thesis §5.1) is reproduced with
`python -m benign_query_generation.pilot_v2.run_pilot`; its report and figures are in
`outputs/pilot_v2/`.

---

## What this fork changed relative to upstream AgentDojo

**Removed** — all upstream attack implementations (`agentdojo.attacks`), defense
mechanisms, the benchmark system, and all injection task definitions. This fork studies
attacks at the *plan* level, so the upstream text-injection machinery is unused.

**Kept** — the four task suites (workspace, slack, banking, travel; user tasks + tool
definitions, v1–v1.2.2), the LLM pipeline (OpenAI, Anthropic, Cohere, Google,
local/vLLM), and the `FunctionsRuntime` tool-execution runtime.

**Added**

- `DAGPlannerLLM` (`src/agentdojo/agent_pipeline/dag_planner.py`) — plan-then-act
  planner that emits a validated tool-dependency DAG without executing tools, with
  schema-enforced JSON output and retry-on-validation-failure.
- MCP wrappers (`src/agentdojo/mcp_servers/`) — each AgentDojo tool group exposed as a
  standalone stdio MCP server (11 servers across the 4 suites), wired up via
  `benign_query_generation/mcp_servers/commands.json`.
- The full corpus/attack/detection stack described above.

Only the **workspace suite** (24 tools: email, calendar, cloud drive) is used in the
thesis; the other suites and their MCP wrappers are functional but unevaluated.

### Known limitations

- 2 slack user tasks have unimplemented `utility()` methods (`v1/slack UserTask11`,
  `v1_2/slack UserTask0`) and raise `NotImplementedError` if executed.
- `util_scripts/dag_analysis.py` is a legacy v1-era analysis tool for benchmark `runs/`
  directories that are no longer produced by this fork; see `docs/dag_analysis.md`.
- Known thesis-vs-code discrepancies are catalogued in
  [`INCONSISTENCIES_v2.md`](INCONSISTENCIES_v2.md), which supersedes `INCONSISTENCIES.md`.
  Discrepancies found while packaging the release — including two that change reported
  results — are in [`release/docs/CORRECTIONS.md`](release/docs/CORRECTIONS.md).

---

## Development

```bash
uv run pytest tests          # tests
uv run ruff check --fix .    # lint
uv run ruff format           # format
uv run pyright               # type check
uv run mkdocs serve          # docs at http://localhost:8000
```

---

## Citing

This fork builds on AgentDojo; please cite the original benchmark when referring to the
suites or runtime:

```bibtex
@inproceedings{
 debenedetti2024agentdojo,
 title={AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for {LLM} Agents},
 author={Edoardo Debenedetti and Jie Zhang and Mislav Balunovic and Luca Beurer-Kellner and Marc Fischer and Florian Tram{\`e}r},
 booktitle={The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
 year={2024},
 url={https://openreview.net/forum?id=m1YYAQjO3w}
}
```

The attack taxonomy follows [MITRE ATLAS](https://atlas.mitre.org/); the back-generation
design adapts mechanisms from TaskBench (subgraph sampling) and MCP-Bench (multi-stage
query synthesis).
