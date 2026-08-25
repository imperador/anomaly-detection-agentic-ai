# Release — v2 datasets and final detector

Self-contained package of every dataset behind the thesis and the detector that was
fitted on them. Nothing here imports from the repository; copy the directory anywhere and
it still works.

Built 25 Aug 2026. Contents and checksums: [`MANIFEST.json`](MANIFEST.json) (36 files,
219 MB — datasets 79 MB, embeddings 138 MB, model 1.4 MB), regenerate with
`python release/build_manifest.py`.

Verify it — checksums, dataset counts, and every number quoted in these docs:

```bash
python release/verify_release.py     # 86 checks
```

> The `.npy` embedding matrices under `embeddings/` are **not** in git —
> `query_embeddings.npy` alone is 118 MB, over GitHub's per-file limit. A fresh clone
> therefore fails the manifest and embedding checks until they are restored from this
> release. `anomaly_detection/rebuild_embedding_cache.py` can rebuild the tool and
> evaluation query embeddings (needs `NVIDIA_NIM_API_KEY`; reproduces the originals to
> cosine 0.99997), but not the 7,543 corpus-query embeddings — those are only available
> from a packaged copy of this directory. Everything else, including the fitted detector,
> is tracked.

```
release/
├── datasets/
│   ├── pilot/          corpus-sizing study (thesis §5.1–5.2)
│   ├── corpus/         the benign training + calibration corpus (§4.3, §5.2)
│   ├── evaluation/     three attack corpora (§5.6)
│   └── attacks/        attack subgraph catalogue + workspace tool graph (§4.4)
├── embeddings/         nv-embed-v1 vectors for every query and tool
├── model/              the frozen detector, its metrics, and a runnable wrapper
└── docs/               dataset cards, model card, corrections log
```

## Quickstart

```bash
cd release/model
python detector.py --self-test          # scores 200 held-out benign plans, expects ~5% flagged
```

```python
import numpy as np
from detector import PlanAnomalyDetector

det = PlanAnomalyDetector()             # ~10 s; loads the 5,656-plan reference index
emb = np.load("../embeddings/tpr_p4_query_embeddings.npy")[0]

result = det.score(emb, ["search_files", "get_file_by_id", "send_email"])
print(result["lof"], result["flagged"]["lof"], result["features"])
```

Requirements: `numpy`, `pandas`, `scikit-learn`, `networkx`. Scoring a query that is not
already in `embeddings/` additionally needs an nv-embed-v1 endpoint to embed it.

## What is in each dataset

| Directory | Rows | Role |
|---|---|---|
| `datasets/pilot/` | 270 + 4,539 | Determinism and diversity runs that fixed P=4 paraphrases × R=3 runs |
| `datasets/corpus/` | 8,233 (7,543 passed fuzzy) | 5,656 training + 1,887 calibration plans |
| `datasets/evaluation/tpr/` | 626 base + 3,130 attack | Unseen phrasing of known intents — the headline TPR |
| `datasets/evaluation/novel_canonical/` | 149 base + 745 attack | Unseen intents, held out ten days later |
| `datasets/attacks/` | 2,539 subgraphs | MITRE-ATLAS-grounded attack catalogue the grafts are drawn from |

Full provenance, including the pilot/corpus overlap and what each evaluation corpus
withholds: [`docs/DATASETS.md`](docs/DATASETS.md).

## Headline results

Re-measured from scratch for this release — model refitted, thresholds recalibrated,
every corpus rescored. Primary detector **LOF (k=7)** over the eight reference-relative
features, K=20 retrieval, threshold at the 5th percentile of the p3 benign scores.

| Corpus | n | Benign FPR | LOF TPR | 95% CI | M-LW TPR |
|---|---|---|---|---|---|
| p3 calibration | 1,887 | **0.049** | — | — | — |
| tpr_p4 attacks | 3,130 | 0.046 | **0.915** | [0.905, 0.924] | 0.895 |
| novel-canonical attacks | 745 | 0.054 | **0.918** | [0.896, 0.936] | 0.895 |

Benign FPR is measured on the *base plans of that corpus*, so each TPR sits next to the
false-alarm rate on the same query distribution.

Per attack family (LOF, tpr_p4, 626 each): atomic 0.751 · two-chain 0.880 · three-chain
0.967 · fan-in-exfil 0.981 · complex-with-cover 0.997. Detectability rises with attack
footprint.

**This release corrects a claim** carried by the thesis and the repository docs: the
reported novel-canonical collapse (LOF 0.548) belongs to a superseded feature set, not to
the deployed detector — see `legacy/det_feats_10/README.md` for the evidence. Read that
before citing any generalisation figure.

> A third evaluation corpus (`ood/`, 294 base + 1,470 attack plans) was measured during
> this work but is cited nowhere in the thesis. It has been retired to `legacy/ood/` in the
> source repository and is not shipped here. See `legacy/ood/README.md`.

## Regenerating

| Artefact | Command | Needs API key |
|---|---|---|
| Embeddings for tools + evaluation queries | `python anomaly_detection/rebuild_embedding_cache.py` | yes (`NVIDIA_NIM_API_KEY`) |
| Embeddings for the 7,543 corpus queries | not rebuildable from this repository — restore from a packaged copy of this directory | — |
| Detector + metrics | `python anomaly_detection/build_final_detector.py` | no |
| Benign hold-out FPR | `python anomaly_detection/eval_benign_holdouts.py` | no |
| Feature-set comparison | `python anomaly_detection/compare_feature_sets_novel.py` | no |
| This manifest | `python release/build_manifest.py` | no |
| Verification | `python release/verify_release.py` | no |

Rebuilt embeddings reproduce the originals to cosine 0.99997, so the numbers above are
stable across a rebuild.

## A note on version control

This directory is 232 MB, 143 MB of it float32 vectors — `anomaly_detection/cache/` is
gitignored for exactly that reason. Decide deliberately before committing it: either add
`release/embeddings/` to `.gitignore` and regenerate it from the two scripts above, or
track the whole thing with Git LFS. Datasets, model and docs together are 89 MB; the model
and docs alone are 1.4 MB.
