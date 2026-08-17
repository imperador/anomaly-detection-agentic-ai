# verification/

Offline audit of the thesis results (`Report/main.md`) against this repository.

**Read [`AUDIT.md`](AUDIT.md) for the findings.** Everything else here is the machinery
that produced them.

## Why this exists

The report's Chapter 5 reports 27 tables. This directory checks each one against the
data, the committed notebook outputs, or the code constants, and records a verdict per
claim so the check is repeatable rather than a one-off read-through.

It supersedes the earlier `INCONSISTENCIES.md`, which contained two false positives
caused by treating repo markdown summaries as evidence. The rule here is: **evidence is
raw data, executed notebook outputs, or code constants — never repo prose.**

## Constraint: everything runs offline

The nv-embed-v1 embedding cache (`anomaly_detection/cache/v2/*.npy`) is gitignored and
absent, and cannot be regenerated (no GPU, no API access). Every notebook loads it at
setup, so **no notebook is executed here** — their committed outputs are parsed as
read-only evidence. Nothing in this directory makes a network call.

## Files

| File | Role |
|---|---|
| `extract_report_tables.py` | Parses all 35 pandoc tables out of `Report/main.md` → `report_tables.json` |
| `recompute_raw.py` | **Tier A** — recomputes corpus/eval-set/pilot figures from `outputs/**/*.jsonl` → `raw_evidence.json` |
| `extract_notebook_evidence.py` | **Tier B** — harvests committed `.ipynb` outputs → `notebook_evidence.json` |
| `check_config_claims.py` | **Tier C** — asserts P/R, feature set, K, k, embedding model, tool names against the code → `config_evidence.json` |
| `claims.yaml` | The claims ledger: one entry per audited claim, with verdict and evidence pointer |
| `audit.py` | Evaluates the ledger, re-derives the machine checks, prints the verdict summary |
| `AUDIT.md` | The report |

`*_evidence.json` and `report_tables.json` are generated; regenerate rather than edit.

## Running

```bash
cd Code/agentdojo
.venv/bin/python verification/extract_report_tables.py
.venv/bin/python verification/recompute_raw.py
.venv/bin/python verification/extract_notebook_evidence.py
.venv/bin/python verification/check_config_claims.py    # exits 1 while claims disagree
.venv/bin/python verification/audit.py                  # exits 1 if a machine check fails
```

`check_config_claims.py` exits non-zero by design: it reports 6 genuine disagreements
between the report and the code. `audit.py` exits zero — its 10 machine checks all
re-derive correctly.

The pilot tables need their analysis modules re-run (no embeddings involved):

```bash
.venv/bin/python -m benign_query_generation.pilot_v2.phase1_determinism
.venv/bin/python -m benign_query_generation.pilot_v2.phase2_diversity
```

These rewrite two committed figures under `outputs/pilot_v2/figures/`; the regeneration
is deterministic, and `git checkout outputs/pilot_v2/figures/` reverts the diff.

## Adding a claim

Append an entry to `claims.yaml`. Give it a `check` block whenever the claim can be
re-derived mechanically — `equals` (compare against a dotted path into
`raw_evidence.json`), `weighted_mean` (a breakdown table must average to the published
overall), or `base_rate` (a derived precision table from a TPR/FPR operating point).
Claims without a `check` carry the verdict recorded during the manual audit plus the
evidence path that settled it.
