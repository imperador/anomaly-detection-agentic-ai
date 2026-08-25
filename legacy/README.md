# Legacy — V1 Constrained-Agent Artefacts

All content in this directory comes from the **v1 dataset**, which used an agent constrained to select only the ground-truth tools of each subgraph. This constraint makes the dataset invalid for anomaly detection evaluation under realistic free-tool-selection conditions.

These files are retained for reference only and must not be used in any analysis or results.

> **Layer numbering — everything in this directory uses the OLD scheme,** from before the
> feature layers were renumbered so that the four layers used by the final detector occupy
> positions 1–4. Nothing here was converted, because the committed executed notebooks are
> records of runs performed under the old names. Translate with:
> old L1→**L5** (structural), L2→**L6** (graph kernel), L3→**L1** (identity),
> L4→**L2** (semantic), L5→**L3** (query–plan), L6→**L4** (retrieval).
> See [`anomaly_detection_v1/README.md`](anomaly_detection_v1/README.md) for the full table.

| Path | Contents |
|---|---|
| `anomaly_detection_v1/` | V1 detection notebooks, generator scripts, and analysis reports |
| `det_feats_10/` | The superseded globally-anchored 10-feature detector and the four notebooks built on it. Produced the wrong novel-canonical result published as thesis Tables 5.26/5.27 — see its README |
| `ood/` | The OOD evaluation corpus (294 base + 1,470 attack plans) and its packaged copies. Verified-correct data, cited nowhere in the thesis — see its README |
| `outputs_run1/` | V1 benign plan corpus (constrained agent, paraphrases p0–p3) |
| `outputs_eval_plans/` | V1 held-out evaluation plans and queries |
| `attack_plans_v1.jsonl` | V1 attack plans grafted onto constrained-agent base plans |
