"""Rebuild `cache/v2/query_embeddings.npy` — the input Tables 5.7-5.9 need.

Requires an **NVIDIA NIM** API key. An OpenRouter key will not work: OpenRouter serves
no embedding models at all (verified: 0 of 413 in its catalogue), and in particular does
not serve `nvidia/nv-embed-v1`. NIM does, and is the endpoint the original cache was
built with (see `anomaly_detection/compute_tpr_p4_embeddings.py`).

Setup:
    1. Get a key at https://build.nvidia.com  (free tier covers this job many times over)
    2. Put it in a `.env` at the repo root:   NVIDIA_NIM_API_KEY=nvapi-...
    3. .venv/bin/python verification/rebuild_query_embeddings.py

Why this is a small job: the corpus is 630 canonicals x 4 paraphrases = 2,520 slots,
each planned 3x. Every run of a slot sends the planner the *identical* query text, so
the (7543, 4096) cache holds only ~2,520 distinct vectors. This script embeds the
**unique** texts (2,521 of them - one slot carries two texts) and broadcasts them back
to one row per plan record, in line order.

Output goes to `cache/v2_rebuild/`, NOT `cache/v2/`. Promote it only after checking the
new vectors against the shipped `release/embeddings/query_embeddings.npy` — per-row
cosine similarity should land around 0.99997, the same tolerance the other rebuilt
caches reproduce to (see `release/README.md`). Overwriting the real cache with vectors
from a different embedding space would invalidate every other embedding-derived table
in the thesis, so do not skip this check.

Progress is checkpointed, so an interrupted run resumes instead of re-billing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent

PLANS = REPO / "outputs/run2/plans.jsonl"
OUT_DIR = HERE.parent / "anomaly_detection" / "cache" / "v2_rebuild"
EMB_OUT = OUT_DIR / "query_embeddings.npy"
TEXTS_OUT = OUT_DIR / "query_texts.json"
CKPT = OUT_DIR / "_partial_embeddings.json"

EMBEDDING_MODEL = "nvidia/nv-embed-v1"
EMBED_DIM = 4096
BATCH_SIZE = 64

PROVIDERS = {
    "nim": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "env": "NVIDIA_NIM_API_KEY",
        "prefix": "nvapi-",
    },
    # OpenRouter exposes an /embeddings route but lists no embedding models. Kept so the
    # question can be settled empirically with --probe rather than argued about.
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env": "OPENROUTER_API_KEY",
        "prefix": "sk-or-",
    },
}


def load_fuzzy_records() -> list[dict]:
    """Passed fuzzy plans, read line-wise and NOT deduplicated by record_id.

    Line order is the contract: `v2_clustering_evaluation.ipynb` indexes the embedding
    array positionally against exactly this sequence.
    """
    recs = [json.loads(ln) for ln in PLANS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [
        r for r in recs
        if r.get("generation_stage") == "fuzzy" and r.get("status", "passed") == "passed"
    ]


def embed_batch(client, batch: list[str], input_type: str | None) -> list[list[float]]:
    """One embeddings call. NIM sometimes requires an input_type; caller decides."""
    kwargs = {"model": EMBEDDING_MODEL, "input": batch}
    if input_type:
        kwargs["extra_body"] = {"input_type": input_type, "truncate": "END"}
    resp = client.embeddings.create(**kwargs)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def probe(client, provider: str) -> None:
    """Send one throwaway string to see whether this provider serves the model."""
    print(f"Probing {provider} for {EMBEDDING_MODEL} ...")
    try:
        vec = embed_batch(client, ["hello"], None)[0]
    except Exception as exc:  # noqa: BLE001 - the failure mode is the answer
        print(f"\n  NOT USABLE via {provider}:\n    {str(exc)[:400]}")
        if provider == "openrouter":
            print(
                "\n  As expected: OpenRouter routes chat/completions, and its catalogue\n"
                "  lists 0 embedding models. Use an NVIDIA NIM key instead —\n"
                "  https://build.nvidia.com (free tier covers this job)."
            )
        sys.exit(1)
    print(f"\n  WORKS via {provider}: returned a {len(vec)}-d vector")
    if len(vec) != EMBED_DIM:
        print(
            f"  ⚠ but dimension is {len(vec)}, not {EMBED_DIM}. That is a DIFFERENT model\n"
            f"  from the one the cache was built with. Do not use it — the vectors would\n"
            f"  not live in the same space as the thesis's other embedding-derived tables."
        )
        sys.exit(1)
    print("  Dimension matches. Re-run without --probe to do the full rebuild.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="nim",
                    help="which endpoint to embed against (default: nim)")
    ap.add_argument("--probe", action="store_true",
                    help="send one test string and report whether the model is served, "
                         "then exit without doing the full run")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError:
        sys.exit("Missing deps. Run: .venv/bin/python -m pip install openai python-dotenv")

    cfg = PROVIDERS[args.provider]
    load_dotenv(REPO / ".env")
    api_key = os.environ.get(cfg["env"], "").strip()

    if not api_key:
        sys.exit(
            f"{cfg['env']} is empty in {REPO / '.env'}\n"
            f"  Paste your key after the '=' (no quotes), then re-run.\n"
            f"  NIM keys start with 'nvapi-' and come from https://build.nvidia.com"
        )
    if not api_key.startswith(cfg["prefix"]):
        other = next((p for p, c in PROVIDERS.items() if api_key.startswith(c["prefix"])), None)
        hint = f"  That looks like a {other} key — try --provider {other}\n" if other else ""
        sys.exit(
            f"{cfg['env']} does not start with '{cfg['prefix']}', so it is probably not a "
            f"{args.provider} key.\n{hint}"
        )

    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
    if args.probe:
        probe(client, args.provider)
        return

    records = load_fuzzy_records()
    texts = [r["query_text"] for r in records]
    unique = sorted(set(texts))
    print(f"Plan rows        : {len(records):,}")
    print(f"Unique query texts: {len(unique):,}  ({len(texts) / len(unique):.2f}x duplication)")
    print(f"Batches          : {(len(unique) + BATCH_SIZE - 1) // BATCH_SIZE} at size {BATCH_SIZE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done: dict[str, list[float]] = {}
    if CKPT.exists():
        done = json.loads(CKPT.read_text(encoding="utf-8"))
        print(f"Resuming: {len(done):,} texts already embedded")

    todo = [t for t in unique if t not in done]
    if todo:
        # The repo's existing scripts send no input_type; fall back to "query" only if
        # the endpoint rejects the plain call, so we match the original convention when
        # we can and still work when the API requires it.
        input_type: str | None = None
        probed = False

        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i : i + BATCH_SIZE]
            for attempt in range(4):
                try:
                    vecs = embed_batch(client, batch, input_type)
                    break
                except Exception as exc:  # noqa: BLE001 - surface any API failure mode
                    msg = str(exc)
                    if not probed and "input_type" in msg.lower():
                        print("  API requires input_type; retrying with 'query'")
                        input_type, probed = "query", True
                        continue
                    if attempt == 3:
                        CKPT.write_text(json.dumps(done), encoding="utf-8")
                        sys.exit(f"Failed after retries: {exc}\nProgress saved to {CKPT}")
                    wait = 2**attempt
                    print(f"  error ({msg[:80]}); retry in {wait}s")
                    time.sleep(wait)

            done.update(dict(zip(batch, vecs)))
            n = i + len(batch)
            if (i // BATCH_SIZE) % 5 == 0 or n >= len(todo):
                print(f"  {n:,}/{len(todo):,} texts")
                CKPT.write_text(json.dumps(done), encoding="utf-8")
            time.sleep(0.05)

    # Broadcast unique vectors back to one row per plan record, in line order.
    arr = np.array([done[t] for t in texts], dtype=np.float32)
    if arr.shape[1] != EMBED_DIM:
        sys.exit(f"Unexpected embedding dim {arr.shape[1]}, expected {EMBED_DIM}")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr /= np.where(norms == 0, 1.0, norms)

    np.save(EMB_OUT, arr)
    TEXTS_OUT.write_text(json.dumps(unique, indent=1), encoding="utf-8")
    CKPT.unlink(missing_ok=True)

    print(f"\nShape {arr.shape} (expected ({len(records)}, {EMBED_DIM}))")
    print(f"Saved {EMB_OUT.relative_to(REPO)}")
    print(
        "\nNext: compare arr against release/embeddings/query_embeddings.npy "
        "(per-row cosine similarity, expect ~0.99997) before promoting to cache/v2/."
    )


if __name__ == "__main__":
    main()
