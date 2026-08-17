"""Generate MANIFEST.json for the release: sizes, checksums, row counts, key columns.

    .venv/bin/python release/build_manifest.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

RELEASE = Path(__file__).resolve().parent
SKIP = {"MANIFEST.json", "build_manifest.py"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict:
    entry = {
        "path": str(path.relative_to(RELEASE)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        entry["rows"] = len(rows)
        entry["passed"] = sum(1 for r in rows if r.get("status") == "passed")
        if rows:
            entry["columns"] = sorted(rows[0].keys())
    elif path.suffix == ".npy":
        import numpy as np

        arr = np.load(path, mmap_mode="r")
        entry["shape"] = list(arr.shape)
        entry["dtype"] = str(arr.dtype)
    return entry


files = sorted(
    p for p in RELEASE.rglob("*") if p.is_file() and p.name not in SKIP and "__pycache__" not in p.parts
)
manifest = {
    "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "release": "v2 plan-anomaly detection — datasets and final detector",
    "files": [describe(p) for p in files],
}
manifest["total_bytes"] = sum(f["bytes"] for f in manifest["files"])

(RELEASE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"{len(manifest['files'])} files, {manifest['total_bytes'] / 1e6:.1f} MB → MANIFEST.json")
for f in manifest["files"]:
    extra = f" rows={f['rows']}" if "rows" in f else (f" shape={f['shape']}" if "shape" in f else "")
    print(f"  {f['path']:58s} {f['bytes'] / 1e6:8.2f} MB{extra}")
