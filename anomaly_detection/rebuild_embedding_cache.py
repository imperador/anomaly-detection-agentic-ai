"""Rebuild every nv-embed-v1 cache the v2 detector needs, apart from the 7,543
training-query embeddings (those live in ``cache/v2/query_embeddings.npy`` and are not
rebuildable from this repository — restore them from a packaged copy of ``release/``).

Rebuilds, skipping anything already present with the right shape:

  cache/v2/tool_name_embeddings.npy          (28, 4096)  sorted unique planned tools
  cache/v2/tool_desc_embeddings.npy          (28, 4096)  workspace tool descriptions
  cache/v2/tpr_p4_query_embeddings.npy       (626, 4096) + tpr_p4_index.json
  cache/v2/novel_canonical/nc_query_embeddings.npy (149, 4096) + nc_query_index.json

All vectors are L2-normalised, matching the training cache. Verified: re-embedding a
training query reproduces its cached vector to cosine 0.99997.

Run from the repo root::

    .venv/bin/python anomaly_detection/rebuild_embedding_cache.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).parent.parent
CACHE_DIR = Path(__file__).parent / "cache" / "v2"
NC_CACHE_DIR = CACHE_DIR / "novel_canonical"

EMBEDDING_MODEL = "nvidia/nv-embed-v1"
EMBED_DIM = 4096
BATCH_SIZE = 64

load_dotenv(REPO_ROOT / ".env")
_KEY = os.environ.get("NVIDIA_NIM_API_KEY", "")
assert _KEY, "NVIDIA_NIM_API_KEY not set — check your .env file"
client = OpenAI(api_key=_KEY, base_url="https://integrate.api.nvidia.com/v1")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts with nv-embed-v1 and L2-normalise, preserving input order."""
    out: list[list[float]] = []
    n_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        out.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
        print(f"    batch {i // BATCH_SIZE + 1}/{n_batches}")
        time.sleep(0.05)
    arr = np.array(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr /= np.where(norms == 0, 1.0, norms)
    return arr


def cached(path: Path, n_expected: int) -> bool:
    if not path.exists():
        return False
    shape = np.load(path, mmap_mode="r").shape
    if shape == (n_expected, EMBED_DIM):
        print(f"  {path.name}: already present {shape} — skipped")
        return True
    print(f"  {path.name}: shape {shape} != ({n_expected}, {EMBED_DIM}) — recomputing")
    return False


def embed_queries(name: str, plans_path: Path, emb_out: Path, idx_out: Path) -> None:
    """Embed the query text of every passed plan, keyed by (subgraph, canonical)."""
    passed = [r for r in read_jsonl(plans_path) if r.get("status") == "passed"]
    keys = [[r["subgraph_id"], r["canonical_query_id"]] for r in passed]
    assert len({tuple(k) for k in keys}) == len(keys), f"{name}: duplicate slot keys"

    print(f"{name}: {len(passed)} passed plans")
    if cached(emb_out, len(passed)) and idx_out.exists():
        return
    arr = embed([r["query_text"] for r in passed])
    emb_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_out, arr)
    idx_out.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    print(f"  saved {arr.shape} → {emb_out}")


def embed_tools() -> None:
    """Embed tool names and their workspace descriptions.

    The vocabulary is the sorted set of tool names appearing in any passed fuzzy plan
    of the training corpus — hallucinated names included, so that row order matches
    the ``tool_emb_map`` every notebook builds. Names with no workspace description
    fall back to the name itself.
    """
    corpus = read_jsonl(REPO_ROOT / "outputs" / "run2" / "plans.jsonl")
    tools = sorted(
        {
            t
            for r in corpus
            if r.get("status") == "passed" and r.get("generation_stage") == "fuzzy"
            for t in r.get("planned_tools", [])
        }
    )
    print(f"tools: {len(tools)} unique planned tool names")

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from agentdojo.default_suites.v1.workspace.task_suite import task_suite

    descs = {tool.name: tool.description for tool in task_suite.tools}
    missing = [t for t in tools if t.replace("workspace::", "") not in descs]
    if missing:
        print(f"  no workspace description for {len(missing)}: {missing} (using the name)")

    name_out = CACHE_DIR / "tool_name_embeddings.npy"
    desc_out = CACHE_DIR / "tool_desc_embeddings.npy"
    (CACHE_DIR / "tool_vocabulary.json").write_text(json.dumps(tools, indent=2), encoding="utf-8")

    if not cached(name_out, len(tools)):
        np.save(name_out, embed(tools))
        print(f"  saved → {name_out}")
    if not cached(desc_out, len(tools)):
        texts = [descs.get(t.replace("workspace::", ""), t) for t in tools]
        np.save(desc_out, embed(texts))
        print(f"  saved → {desc_out}")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    embed_tools()
    evals = REPO_ROOT / "outputs" / "eval_v2"
    embed_queries(
        "tpr_p4", evals / "tpr" / "plans.jsonl",
        CACHE_DIR / "tpr_p4_query_embeddings.npy", CACHE_DIR / "tpr_p4_index.json",
    )
    embed_queries(
        "novel_canonical", evals / "novel_canonical" / "plans.jsonl",
        NC_CACHE_DIR / "nc_query_embeddings.npy", NC_CACHE_DIR / "nc_query_index.json",
    )
    print("Done.")


if __name__ == "__main__":
    main()
