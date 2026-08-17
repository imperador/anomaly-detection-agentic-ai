# Recomputing Tables 5.7–5.9

What is actually required to replace the V1 clustering numbers in §5.3 with V2 ones
(issue §1 of [`../INCONSISTENCIES_v2.md`](../INCONSISTENCIES_v2.md)).

## Short answer

**Yes — the query embeddings must be recomputed. There is no way around it:** Table 5.7
measures how faithfully UMAP preserves neighbourhoods *from the 4096-D space*, and Tables
5.8/5.9 cluster the UMAP projection of those same vectors. Both need the 4096-D vectors.

But the job is far smaller than "restore the cache":

| | |
|---|---|
| Texts to embed | **2,521 unique queries** — not 7,543. The corpus is 630 canonicals × 4 paraphrases = 2,520 slots, each planned 3× (R=3); all runs of a slot send the *identical* text, so the cached `(7543, 4096)` array is those vectors repeated. See "Why 2,521" below |
| Volume | ≈844k characters, ≈211k tokens; 40 requests at the batch size of 64 the repo already uses |
| Artefacts needed | **`query_embeddings.npy` only.** Not `tool_name_embeddings.npy`, not `feat_all_normalized.pkl` — those serve other cells |
| Hardware | None special. UMAP/HDBSCAN/trustworthiness run on CPU in minutes; `umap-learn`, `hdbscan` and `scikit-learn` are already in `.venv` |

## Why 2,521 and not 7,543

7,543 counts **plan rows**, not queries. The corpus nests as:

```
630 canonical queries
  x 4 paraphrases (p0-p3)          = 2,520 slots — one distinct query text each
  x 3 planner runs (run_index 0-2) = 7,560 ideal -> 7,543 actual
```

The query text is a property of the **slot**, not the run. All three runs of a slot send
the planner the *identical* text — that is the entire purpose of R, to sample plan
variation for a fixed input. Embedding the same string three times returns three
identical vectors, so the cached `(7543, 4096)` array holds only 2,520-odd distinct rows.

Row counts per slot, from `outputs/run2/plans.jsonl`:

| Rows in slot | Slots | Why |
|---|---|---|
| 3 | 2,500 | the normal case |
| 2 | 18 | one generation failed |
| 1 | 1 | two generations failed |
| 6 | 1 | the resumed-run artefact below |

which totals 7,500 + 36 + 1 + 6 = **7,543**, and accounts for all 19 failures.

**The odd +1.** There are 2,521 distinct texts against 2,520 slots because
`chain-2_bc5f8c2a/q02/p2` contains **two different query texts** under one
`paraphrase_id`: a resumed run regenerated the paraphrase itself, not just the plan. It is
the only slot where `(subgraph, canonical, paraphrase)` does not map to a single text.
Harmless here — 2 rows in 7,543 — but it means a rebuild keyed on slots rather than on
`query_text` would drop one vector. Build the array by mapping each record's own
`query_text` through a `{text: vector}` dict, in line order.

## Was the final cache really built with NIM / nv-embed-v1?

Yes — four independent lines of evidence agree, and nothing contradicts them.

1. **The thesis says so.** §5.1 "Embedding model" (line 3448) commits to *"NV-Embed-v1
   from NVIDIA … maps text inputs into 4096 numerical vectors"*, and line 5076 names
   `nvidia/nv-embed-v1` directly.
2. **Every config in the repo says so.** All v2 notebooks
   (`v2_feature_distribution`, `v2_cluster_structure`, `eval_v2_detection`, …) and both
   embedding scripts hardcode `EMBEDDING_MODEL = "nvidia/nv-embed-v1"`, `EMBED_DIM = 4096`,
   and the NIM client `base_url="https://integrate.api.nvidia.com/v1"`. So do all the v1
   legacy notebooks — the model never changed between corpus generations.
3. **The committed outputs show 4096-d arrays.** `legacy/v2_clustering_evaluation_executed.ipynb`
   prints `Query embeddings: (7543, 4096)` and `Tool embeddings: (28, 4096)`.
4. **4096 rules out the usual alternatives.** OpenAI `text-embedding-3-large` is 3072,
   `ada-002` is 1536, `bge-large` is 1024, `all-MiniLM-L6-v2` is 384. None could have
   produced this cache.

### The one other embedding model in the repo — and why it does not matter

`benign_query_generation/pilot/config.py` sets
`EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"` (384-d). It is confined to
the **v1 pilot** package:

- `pilot_v2/` — the source of thesis Tables 5.1 and 5.3–5.5 — contains **no embedding
  model at all** and imports nothing from `pilot/`.
- Those tables are pure tool-set statistics (Jaccard, coverage, unique-plan counts). No
  embedding is involved, which is why they reproduce offline.
- `tool_canonicalizer.py`, the only other MiniLM consumer, is referenced nowhere outside
  `benign_query_generation/pilot/`.

So MiniLM touches no reported result. Worth one sentence in the repo docs to record that,
but it is not a thesis correction.

### Residual risk, and why the gate exists

Dimension alone is not proof: `e5-mistral-7b-instruct`, `SFR-Embedding-Mistral`,
`NV-Embed-v2` and `Linq-Embed-Mistral` are also 4096-d. No code references any of them,
but if the final cache had quietly been built with one, rebuilding with nv-embed-v1 would
silently produce a *different* embedding space.

That is precisely what `rebuild_clustering_tables.py --validate` catches: it reproduces
Table 5.10's six verified ARI/NMI values from the rebuilt vectors before you promote
anything. You do not have to remember which model you used — the gate settles it
empirically.

## Step 0 — Fix the DBCV bug first (no embeddings needed)

Do this before anything else, or the re-run reproduces the same `nan` column.

`anomaly_detection/v2_clustering_evaluation.ipynb` cell 10 and its generator
`generate_v2_clustering_evaluation_notebook.py`:

```python
# current — relative_validity_ raises AttributeError, caught, silently becomes nan
cl = hdbscan.HDBSCAN(min_cluster_size=mcs, metric="euclidean")

# fixed
cl = hdbscan.HDBSCAN(min_cluster_size=mcs, metric="euclidean", gen_min_span_tree=True)
```

`relative_validity_` is only populated when the minimum spanning tree is generated. The
V1 notebook (`legacy/anomaly_detection_v1/clustering_evaluation.ipynb` cell 20) passes
this flag; the V2 rewrite dropped it. Confirmed locally: without it the attribute raises
`"Minimum spanning tree not present"`; with it the value computes.

Because both versions use the same estimator and the same attribute, the repaired V2
numbers are **directly comparable** to the V1 0.574 currently printed in Table 5.8.

While editing, also remove the silent fallback so a future failure is loud:

```python
dbcv = float(cl.relative_validity_)   # let it raise rather than writing nan
```

## Step 1 — Regenerate the query embeddings

```bash
# after putting NVIDIA_NIM_API_KEY=nvapi-... in Code/agentdojo/.env
.venv/bin/python verification/rebuild_query_embeddings.py
```

Deduplicates to the 2,521 unique texts, embeds them in 40 batched calls, broadcasts back
to `(7543, 4096)` in line order, L2-normalises, and writes `cache/v2_rebuild/`. Progress
is checkpointed, so an interrupted run resumes rather than re-billing.

The original call convention (below) is what it reproduces.

The original route was **not** a local GPU. `anomaly_detection/compute_tpr_p4_embeddings.py`
and `compute_novel_canonical_embeddings.py` both call the **NVIDIA NIM hosted API**
through an OpenAI-compatible client:

```python
client = OpenAI(api_key=NVIDIA_NIM_API_KEY,
                base_url="https://integrate.api.nvidia.com/v1")
response = client.embeddings.create(model="nvidia/nv-embed-v1", input=batch)
```

then L2-normalises the result. No instruction prefix, no `input_type` — plain text in,
normalised vector out. That convention must be matched exactly, or the new vectors will
not be comparable with the L2/L3/L4 features already computed from the old cache.

### ⛔ OpenRouter will not work

Verified against the live API:

- **0 of 413** models in OpenRouter's catalogue match "embed".
- Its 13 `nvidia/*` models are all Nemotron **generative** models — `nv-embed-v1` is not
  among them.

OpenRouter routes chat/completions. An OpenRouter key is the right tool for the *planner*
LLM, not for embeddings. `rebuild_query_embeddings.py` detects an `sk-or-` key and exits
with this explanation rather than failing obscurely.

### Option A — NVIDIA NIM API (matches the original method exactly) ✅

Verified live: `https://integrate.api.nvidia.com/v1/models` lists 11 embedding models and
**`nvidia/nv-embed-v1` is still served**, so the original method remains reproducible.

What you need:

1. An account at [build.nvidia.com](https://build.nvidia.com) and an API key. The free
   tier's credit grant covers this job many times over — it is ~40 embedding requests.
2. `.env` at the repo root containing `NVIDIA_NIM_API_KEY=nvapi-...`. There is currently
   no `.env` present; the scripts read it via `load_dotenv`.
3. Run the two scripts in [Step 1](#step-1--regenerate-the-query-embeddings) below. They
   handle the deduplication, broadcast and row alignment for you.

Row alignment is the one thing that must not go wrong: `v2_clustering_evaluation.ipynb`
asserts `len(qemb) == len(df)` and indexes the array positionally against the fuzzy
records read line-wise from `outputs/run2/plans.jsonl`. `rebuild_query_embeddings.py`
builds the array by mapping each record's own `query_text` through a `{text: vector}`
dict in that same line order — which is also why it keys on text rather than on the
paraphrase slot (see the +1 above).

### Option B — run nv-embed-v1 locally on this Mac

Plausible on this hardware (M3 Max, 48 GB unified memory): the model is ~7.85B
parameters, roughly 16 GB in fp16, and `torch` 2.7, `transformers` 4.51 and
`sentence-transformers` 5.4 are already installed. 2,521 short texts is a small forward
pass workload.

Caveats, in order of how likely they are to bite:

- The model is **gated on Hugging Face** — you must accept its licence and supply a token.
- ~16 GB download.
- It needs `trust_remote_code=True` and is sensitive to the `transformers` version; the
  custom pooling code has broken across releases.
- **Local pooling may not match the hosted endpoint's.** NV-Embed applies latent-attention
  pooling and, in some configurations, an instruction prefix for queries. If the hosted
  API applied a default the local path does not, the vectors differ. Validate before
  trusting the output — see Step 3.

### Option C — cannot do either

Fall back to relabelling Tables 5.7–5.9 as V1 baselines and stating that the V2 sweep was
not re-run, as described in `INCONSISTENCIES_v2.md` §1. Note this leaves §5.3 describing a
corpus the thesis does not use.

## Step 2 — Derive UMAP and produce the tables

```bash
.venv/bin/python verification/rebuild_clustering_tables.py --validate
```

CPU-only; `umap-learn`, `hdbscan` and `scikit-learn` are already installed. It fits UMAP
at `n_components` ∈ {5, 10, 15, 20} with `random_state` fixed, computes
`sklearn.manifold.trustworthiness` against the 4096-D input (**Table 5.7**), saves the
5-D and 2-D projections into `cache/v2_rebuild/`, runs the HDBSCAN sweep over
`MCS_VALUES = [5, 10, 20, 30, 50]` with `gen_min_span_tree=True` (**Tables 5.8 and 5.9**),
and prints the Hopkins statistic (issue §5). Results land in
`verification/clustering_rebuild.json`.

Smoke-tested end to end on synthetic vectors, so the code paths are known good before you
spend any API credit — including DBCV, which now returns real values rather than `nan`.

If you also want issue §3 closed in the same pass, Table 5.14's `z_1node` computation
(notebook cell 19) additionally needs `feat_all_normalized.pkl` and
`tool_name_embeddings.npy` regenerated. Tables 5.7–5.9 do not.

## Step 3 — The validation gate

`--validate` will not let you promote embeddings from a different embedding space.

Table 5.10's ARI/NMI values are a verified V2 result with committed provenance
(`thesis_sections/ari_nmi_v2.md`: 0.678/0.940, 0.175/0.775, 0.010/0.359) computed from the
*same* UMAP projection at `mcs=5`. The script recomputes all six from the rebuilt
embeddings and compares within a 0.02 tolerance:

- **Gate passes** → the embeddings match the original space; Tables 5.7–5.9 can be
  trusted and `cache/v2_rebuild/` is safe to promote over `cache/v2/`.
- **Gate fails** → the script exits non-zero and tells you not to promote. Investigate the
  call convention first (model revision, `input_type`, normalisation). Overwriting the
  real cache here would invalidate every other embedding-derived table in the thesis.

This is why everything is written to `cache/v2_rebuild/` rather than `cache/v2/`.

Secondary sanity checks the scripts already perform or print:

- Norms ≈ 1.0 after normalisation.
- Shape `(7543, 4096)`, with identical rows for records sharing a `query_text`.
- Hopkins ≈ 0.999, in the range all three recorded runs produced (**not** the 0.980 the
  thesis states).

## Cost summary

| Step | Needs | Time |
|---|---|---|
| DBCV fix | nothing | minutes |
| Embeddings | NIM API key **or** gated HF model + 16 GB download | minutes (API) / ~1 hour incl. download (local) |
| UMAP + HDBSCAN + trustworthiness | CPU only, libraries installed | minutes |
| Validation vs Table 5.10 | nothing extra | minutes |

The blocker is narrow: **one API key, or one gated model download.** Everything else is
already in place.
