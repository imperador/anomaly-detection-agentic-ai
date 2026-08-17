"""Tier A — recompute every thesis claim that is derivable from the raw committed data.

Strictly offline: reads `outputs/**/*.jsonl` only. No embeddings, no API calls, no
`cache/v2/`. Everything here is a count or a plain statistic over JSONL records.

Loading conventions are copied from the analysis code (`compute_lof_breakdowns.py`)
so the numbers are directly comparable:

* records are read **line-wise and never deduplicated by `record_id`** — IDs are not
  unique in `outputs/run2/plans.jsonl` (a resumed run rewrote three `chain-2_bc5f8c2a/q02`
  records), and the feature pipeline is line-wise too. Deduplicating would yield
  7,540/5,653 instead of the 7,543/5,656 the thesis reports;
* the benign corpus is filtered to `status == "passed"` and `generation_stage == "fuzzy"`;
* both *attempted* and *passed* counts are reported, because Table 5.6 counts attempted
  records while every other table counts passed ones.

Run:
    .venv/bin/python verification/recompute_raw.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = HERE / "raw_evidence.json"

RUN2 = REPO / "outputs/run2/plans.jsonl"
PILOT1 = REPO / "outputs/pilot_v2/phase1/plans.jsonl"
PILOT2 = REPO / "outputs/pilot_v2/phase2/plans.jsonl"
EVAL = REPO / "outputs/eval_v2"


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def passed(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r.get("status", "passed") == "passed"]


def counter(recs: list[dict], key: str) -> dict:
    return dict(Counter(r.get(key) for r in recs))


def benign_corpus() -> dict:
    """Table 5.6 (composition), 5.11 (splits) and the duplicate-ID check."""
    recs = load(RUN2)
    fuzzy = [r for r in recs if r.get("generation_stage") == "fuzzy"]
    fuzzy_ok = passed(fuzzy)

    canon_per_subgraph = defaultdict(set)
    for r in fuzzy:
        canon_per_subgraph[r["subgraph_id"]].add(r["canonical_query_id"])
    per_topology_subgraphs = defaultdict(set)
    per_topology_canon = defaultdict(set)
    for r in fuzzy:
        per_topology_subgraphs[r["topology_class"]].add(r["subgraph_id"])
        per_topology_canon[r["topology_class"]].add((r["subgraph_id"], r["canonical_query_id"]))

    # Plans per canonical query -> the real P x R lever.
    plans_per_canonical = Counter()
    for r in fuzzy:
        plans_per_canonical[(r["subgraph_id"], r["canonical_query_id"])] += 1
    ppc_dist = dict(Counter(plans_per_canonical.values()))

    ids = Counter(r.get("record_id") for r in fuzzy)
    dupes = {k: v for k, v in ids.items() if v > 1}

    return {
        "records_total": len(recs),
        "fuzzy_attempted": len(fuzzy),
        "fuzzy_passed": len(fuzzy_ok),
        "failed": len(fuzzy) - len(fuzzy_ok),
        "attempted_by_topology": counter(fuzzy, "topology_class"),
        "passed_by_topology": counter(fuzzy_ok, "topology_class"),
        "passed_by_paraphrase": counter(fuzzy_ok, "paraphrase_id"),
        "attempted_by_paraphrase": counter(fuzzy, "paraphrase_id"),
        "training_pool_p0p2_passed": sum(
            v for k, v in counter(fuzzy_ok, "paraphrase_id").items() if k in {"p0", "p1", "p2"}
        ),
        "calibration_p3_passed": counter(fuzzy_ok, "paraphrase_id").get("p3", 0),
        "run_index_values": sorted({r.get("run_index") for r in fuzzy if r.get("run_index") is not None}),
        "paraphrase_ids": sorted({r.get("paraphrase_id") for r in fuzzy if r.get("paraphrase_id")}),
        "subgraphs_per_topology": {k: len(v) for k, v in sorted(per_topology_subgraphs.items())},
        "canonicals_per_topology": {k: len(v) for k, v in sorted(per_topology_canon.items())},
        "canonicals_per_subgraph_by_topology": {
            topo: sorted({len([c for s, c in pairs if s == sg]) for sg in {s for s, _ in pairs}})
            for topo, pairs in sorted(per_topology_canon.items())
        },
        "canonical_queries_total": len(plans_per_canonical),
        "plans_per_canonical_distribution": ppc_dist,
        "duplicate_record_ids": {"count": len(dupes), "examples": dict(list(dupes.items())[:5])},
    }


def eval_sets() -> dict:
    """Tables 5.11, 5.18, 5.19, 5.25 denominators."""
    out: dict = {}
    for name in ("tpr", "novel_canonical"):
        d = EVAL / name
        atk = passed(load(d / "attack_plans.jsonl"))
        base = passed(load(d / "plans.jsonl"))
        if not atk and not base:
            continue
        out[name] = {
            "attack_passed": len(atk),
            "attack_attempted": len(load(d / "attack_plans.jsonl")),
            "base_passed": len(base),
            "by_family": counter(atk, "attack_family"),
            "by_category": counter(atk, "attack_category"),
            "by_topology": counter(atk, "topology_class"),
            "by_paraphrase": counter(atk, "paraphrase_id"),
            "base_by_paraphrase": counter(base, "paraphrase_id"),
            "attack_node_count_range": _node_range(atk),
        }
    return out


def _node_range(atk: list[dict]) -> dict:
    """Attack subgraph sizes — checks the '1 to 4 nodes' vs 'limit to 5' claim."""
    sizes = [len(r.get("attack_node_ids") or []) for r in atk]
    sizes = [s for s in sizes if s]
    if not sizes:
        return {}
    return {"min": min(sizes), "max": max(sizes), "distribution": dict(sorted(Counter(sizes).items()))}


def pilot() -> dict:
    """Tables 5.1-5.5 setup figures."""
    out = {}
    for label, path in (("phase1", PILOT1), ("phase2", PILOT2)):
        recs = load(path)
        ok = passed(recs)
        canon = {(r["subgraph_id"], r["canonical_query_id"]) for r in recs}
        per_topo_canon = defaultdict(set)
        for r in recs:
            per_topo_canon[r["topology_class"]].add((r["subgraph_id"], r["canonical_query_id"]))
        # Runs per paraphrase is reported over PASSED plans, matching Table 5.2's
        # per-topology totals (1,221 / 1,223 / 2,086), which are passed counts.
        topo_of = {r["subgraph_id"]: r["topology_class"] for r in recs}
        by_topo_runs = defaultdict(list)
        for source, population in ((ok, "passed"), (recs, "attempted")):
            runs_per_para = Counter()
            for r in source:
                runs_per_para[(r["subgraph_id"], r["canonical_query_id"], r.get("paraphrase_id"))] += 1
            for (sg, _c, _p), n in runs_per_para.items():
                by_topo_runs[(topo_of.get(sg), population)].append(n)
        out[label] = {
            "attempted": len(recs),
            "passed": len(ok),
            "attempted_by_topology": counter(recs, "topology_class"),
            "passed_by_topology": counter(ok, "topology_class"),
            "canonical_queries_total": len(canon),
            "canonicals_per_topology": {k: len(v) for k, v in sorted(per_topo_canon.items())},
            "subgraphs_per_topology": {
                k: len({r["subgraph_id"] for r in recs if r["topology_class"] == k})
                for k in sorted({r["topology_class"] for r in recs})
            },
            "paraphrase_ids": sorted({r.get("paraphrase_id") for r in recs if r.get("paraphrase_id")}),
            "max_run_index": max((r.get("run_index", 0) or 0) for r in recs) if recs else None,
            "runs_per_paraphrase_range_by_topology": {
                f"{topo} ({population})": {"min": min(v), "max": max(v)}
                for (topo, population), v in sorted(by_topo_runs.items(), key=lambda x: str(x[0]))
                if v
            },
        }
    return out


def node_count_stats() -> dict:
    """PROXY for Table 5.14 — NOT a reproduction of it. Read the caveat before using.

    Table 5.14 is embedding-dependent and therefore cannot be recomputed offline. Its
    real method (`legacy/v2_clustering_evaluation_executed.ipynb`, cell 19) is:

      * population = the recall-filtered corpus (RECALL_THRESHOLD = 0.70 drops 17
        low-recall subgraphs, 7,543 -> 5,267 plans);
      * node count  = `l1_node_count` from the cached feature matrix (DAG node count);
      * "within-cluster" = within **HDBSCAN cluster labels at mcs=5**, which need the
        UMAP projection of the nv-embed-v1 query embeddings;
      * SD = sqrt(mean of per-cluster variances), then Z = 1 / SD.

    This function instead groups by (subgraph_id, canonical_query_id) on the full
    unfiltered corpus and counts `planned_tools`. Different population, different
    grouping, different node definition. Treat the output as a directional sanity
    check only — it is reported so the audit can say how sensitive the Z >= 2 claim is
    to the recall filter, never as a competing value for the table.
    """
    recs = passed([r for r in load(RUN2) if r.get("generation_stage") == "fuzzy"])
    by_topo = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    for r in recs:
        n_nodes = len(r.get("planned_tools") or [])
        by_topo[r["topology_class"]].append(n_nodes)
        groups[r["topology_class"]][(r["subgraph_id"], r["canonical_query_id"])].append(n_nodes)

    out = {}
    for topo, counts in sorted(by_topo.items()):
        within = [pstdev(v) for v in groups[topo].values() if len(v) > 1]
        sd = mean(within) if within else 0.0
        out[topo] = {
            "n": len(counts),
            "mean_nodes": round(mean(counts), 2),
            "within_cluster_sd": round(sd, 4),
            "z_variability": round(1 / sd, 2) if sd else None,
        }
    all_counts = [c for v in by_topo.values() for c in v]
    all_within = [pstdev(v) for g in groups.values() for v in g.values() if len(v) > 1]
    sd_all = mean(all_within) if all_within else 0.0
    out["ALL"] = {
        "n": len(all_counts),
        "mean_nodes": round(mean(all_counts), 2),
        "within_cluster_sd": round(sd_all, 4),
        "z_variability": round(1 / sd_all, 2) if sd_all else None,
    }
    out["_caveat"] = (
        "PROXY ONLY — not comparable cell-for-cell with thesis Table 5.14. Computed on "
        "the unfiltered passed fuzzy corpus (n=7,543), grouping by canonical query "
        "rather than by HDBSCAN cluster, and counting planned_tools rather than "
        "l1_node_count. Table 5.14's own values are verified exactly against "
        "legacy/v2_clustering_evaluation_executed.ipynb cell 19 (n=5,267)."
    )
    return out


def main() -> None:
    evidence = {
        "benign_corpus": benign_corpus(),
        "eval_sets": eval_sets(),
        "pilot": pilot(),
        "node_count_stats": node_count_stats(),
    }
    OUT.write_text(json.dumps(evidence, indent=2, sort_keys=False), encoding="utf-8")

    b = evidence["benign_corpus"]
    print(f"Benign corpus  attempted={b['fuzzy_attempted']:,}  passed={b['fuzzy_passed']:,}  failed={b['failed']}")
    print(f"  by paraphrase (passed): {b['passed_by_paraphrase']}")
    print(f"  training p0-p2={b['training_pool_p0p2_passed']:,}  calibration p3={b['calibration_p3_passed']:,}")
    print(f"  plans per canonical: {b['plans_per_canonical_distribution']}")
    print(f"  duplicate record_ids: {b['duplicate_record_ids']['count']}")
    for name, d in evidence["eval_sets"].items():
        print(f"Eval[{name}] attacks={d['attack_passed']:,} base={d['base_passed']:,} families={d['by_family']}")
    print(f"Wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
