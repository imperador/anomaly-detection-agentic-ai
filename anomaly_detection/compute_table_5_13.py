"""Derive thesis Table 5.13 (per-feature benign vs attack statistics) without re-scoring.

Why this exists
---------------
`v2_metrics_extended.ipynb` now contains a section 3b that computes this table
directly from `benign_scores["feat"]` / `atk_scores["feat"]`. Executing that
notebook requires the nv-embed-v1 embedding cache (`cache/v2/*.npy`), which is
gitignored and is not present on every machine.

The identical statistics are already recorded in the executed output of
`v2_detection_eval_refrel.ipynb`, which builds the same 8-D DET_FEATS_V2 matrices
over the same populations (n=1,887 benign p3 plans, n=3,130 tpr_p4 attack plans)
with the same K=20 reference-relative scoring. That cell prints
`DataFrame(...).describe()`, whose `mean` and `std` rows (std is ddof=1, matching
the table definition) are exactly the inputs Table 5.13 needs.

This script parses those printed statistics and computes

    Z = |mean_attack - mean_benign| / sd_benign

so the thesis table has a re-runnable provenance rather than hand-copied numbers.
It also cross-checks the means against the independent run recorded in
`v2attacks_detection_eval.ipynb`.

Run:
    python anomaly_detection/compute_table_5_13.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REFREL_NB = HERE / "v2_detection_eval_refrel.ipynb"
ATTACKS_NB = HERE / "v2attacks_detection_eval.ipynb"

DET_FEATS_V2 = [
    "l1_sensitive_residual",
    "l1_act_residual",
    "l2_ref_centroid_dist",
    "l2_ref_desc_centroid_dist",
    "l3_ref_q2tool_mean_residual",
    "l3_ref_q2tool_min_residual",
    "l4_min_tool_recall_k",
    "l4_zero_tool_count",
]

Z_INCLUSION_THRESHOLD = 1.0


def iter_outputs(nb_path: Path):
    """Yield every text output in an executed notebook."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            text = out.get("text", "")
            if not text and "data" in out:
                text = out["data"].get("text/plain", "")
            if isinstance(text, list):
                text = "".join(text)
            if text:
                yield text


def parse_describe_row(block: str, row: str) -> np.ndarray:
    """Pull one row (e.g. 'mean', 'std', 'count') out of a printed describe() block."""
    match = re.search(rf"^{row}\s+(.*)$", block, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"row {row!r} not found in describe block")
    values = [float(v) for v in match.group(1).split()]
    if len(values) != len(DET_FEATS_V2):
        raise ValueError(f"row {row!r}: expected {len(DET_FEATS_V2)} values, got {len(values)}")
    return np.array(values)


def find_describe_block(marker: str) -> str:
    """Return the printed describe() block that follows `marker` in the refrel notebook."""
    for text in iter_outputs(REFREL_NB):
        if marker not in text:
            continue
        block = text[text.index(marker) :]
        # The block ends at the blank line before the following "Expected:" commentary.
        end = block.find("\nExpected:")
        return block if end == -1 else block[:end]
    raise ValueError(f"marker {marker!r} not found in {REFREL_NB.name} outputs")


def cross_check_means(mu_b: np.ndarray, mu_a: np.ndarray) -> bool | None:
    """Compare against the independent feature-mean table in v2attacks_detection_eval.ipynb."""
    if not ATTACKS_NB.exists():
        return None
    for text in iter_outputs(ATTACKS_NB):
        if "benign_mean" not in text or "tpr_atk_mean" not in text:
            continue
        alt_b, alt_a = [], []
        for feat in DET_FEATS_V2:
            match = re.search(rf"^{re.escape(feat)}\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", text, re.MULTILINE)
            if match is None:
                return None
            alt_b.append(float(match.group(1)))
            alt_a.append(float(match.group(2)))
        # Both notebooks print to 4 dp, so an exact match is expected.
        return bool(np.allclose(mu_b, alt_b, atol=5e-5) and np.allclose(mu_a, alt_a, atol=5e-5))
    return None


def main() -> None:
    benign_block = find_describe_block("Benign p3 eval plan feature statistics")
    attack_block = find_describe_block("Attack plan feature statistics")

    n_b = int(parse_describe_row(benign_block, "count")[0])
    n_a = int(parse_describe_row(attack_block, "count")[0])

    mu_b = parse_describe_row(benign_block, "mean")
    sd_b = parse_describe_row(benign_block, "std")
    mu_a = parse_describe_row(attack_block, "mean")
    sd_a = parse_describe_row(attack_block, "std")

    Z = np.abs(mu_a - mu_b) / np.where(sd_b == 0, 1e-9, sd_b)

    table = pd.DataFrame(
        {
            "feature": DET_FEATS_V2,
            "benign_mean": mu_b.round(4),
            "benign_sd": sd_b.round(4),
            "attack_mean": mu_a.round(4),
            "attack_sd": sd_a.round(4),
            "Z": Z.round(2),
        }
    )

    print(f"Table 5.13 — benign p3 calibration plans (n={n_b:,}) vs tpr_p4 attack plans (n={n_a:,})")
    print(f"Source: {REFREL_NB.name} (executed outputs)")
    print()
    print(table.to_string(index=False))
    print()

    n_pass = int((Z >= Z_INCLUSION_THRESHOLD).sum())
    print(f"Features with Z >= {Z_INCLUSION_THRESHOLD}: {n_pass} / {len(DET_FEATS_V2)}")
    print(f"Weakest feature: {DET_FEATS_V2[int(Z.argmin())]} (Z = {Z.min():.2f})")

    checked = cross_check_means(mu_b, mu_a)
    if checked is None:
        print("Cross-check: skipped (v2attacks_detection_eval.ipynb outputs unavailable)")
    else:
        print(f"Cross-check vs v2attacks_detection_eval.ipynb feature means: {'PASS' if checked else 'FAIL'}")
        if not checked:
            raise SystemExit("Cross-check failed — the two notebooks disagree; investigate before citing.")


if __name__ == "__main__":
    main()
