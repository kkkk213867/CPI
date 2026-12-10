from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("experiments").resolve()))

from common import write_table  # noqa: E402


CANDIDATE = "certified_partial_id_hull"
BASELINE = "isotonic_residual_conformal"


def paired_ci(delta: np.ndarray, rng: np.random.Generator, reps: int) -> tuple[float, float, float]:
    delta = np.asarray(delta, dtype=float)
    delta = delta[np.isfinite(delta)]
    draws = rng.integers(0, len(delta), size=(reps, len(delta)))
    boot = delta[draws].mean(axis=1)
    return float(delta.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=Path("outputs/pubchem"))
    parser.add_argument("--table-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(20261202)
    intervals = pd.read_csv(args.result_dir / "interval_target_seed_metrics.csv")
    decisions = pd.read_csv(args.result_dir / "decision_target_seed_metrics.csv")
    rows = []

    interval_target = (
        intervals.groupby(["target_chembl_id", "method"], as_index=False)
        .agg(
            interval_retention=("interval_retention", "mean"),
            coverage90=("coverage90", "mean"),
            median_width=("median_width", "mean"),
            mae=("mae", "mean"),
        )
    )
    candidate = interval_target[interval_target["method"].eq(CANDIDATE)]
    baseline = interval_target[interval_target["method"].eq(BASELINE)]
    merged = candidate.merge(baseline, on="target_chembl_id", suffixes=("_candidate", "_baseline"))
    for metric, sign in [
        ("interval_retention", 1.0),
        ("coverage90", 1.0),
        ("median_width", -1.0),
        ("mae", -1.0),
    ]:
        delta = sign * (
            merged[f"{metric}_candidate"].to_numpy(dtype=float)
            - merged[f"{metric}_baseline"].to_numpy(dtype=float)
        )
        mean, low, high = paired_ci(delta, rng, args.bootstrap_reps)
        rows.append(
            {
                "task": "interval",
                "threshold": np.nan,
                "metric": metric,
                "positive_means_certified_pi_better": True,
                "paired_target_delta": mean,
                "ci95_low": low,
                "ci95_high": high,
                "n_targets": len(delta),
            }
        )

    decisions["error_mass"] = (
        decisions["decision_acceptance"] * decisions["decision_risk"].fillna(0.0)
    )
    decision_target = (
        decisions.groupby(["threshold", "target_chembl_id", "method"], as_index=False)
        .agg(
            decision_acceptance=("decision_acceptance", "mean"),
            decision_risk=("decision_risk", "mean"),
            error_mass=("error_mass", "mean"),
            true_hit_yield=("true_hit_yield", "mean"),
        )
    )
    for threshold, block in decision_target.groupby("threshold"):
        candidate = block[block["method"].eq(CANDIDATE)]
        baseline = block[block["method"].eq(BASELINE)]
        merged = candidate.merge(baseline, on="target_chembl_id", suffixes=("_candidate", "_baseline"))
        for metric, sign in [
            ("decision_acceptance", 1.0),
            ("decision_risk", -1.0),
            ("error_mass", -1.0),
            ("true_hit_yield", 1.0),
        ]:
            delta = sign * (
                merged[f"{metric}_candidate"].to_numpy(dtype=float)
                - merged[f"{metric}_baseline"].to_numpy(dtype=float)
            )
            mean, low, high = paired_ci(delta, rng, args.bootstrap_reps)
            rows.append(
                {
                    "task": "decision",
                    "threshold": threshold,
                    "metric": metric,
                    "positive_means_certified_pi_better": True,
                    "paired_target_delta": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_targets": int(np.isfinite(delta).sum()),
                }
            )
    table = pd.DataFrame(rows).round(6)
    write_table(
        table,
        args.table_dir / "pubchem_paired.csv",
        args.table_dir / "pubchem_paired.md",
    )
    manifest_path = args.result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tables"] = ["pubchem_cohort", "pubchem_intervals", "pubchem_decisions", "pubchem_paired"]
    manifest["paired_bootstrap"] = "average seed repeats within target, then resample targets 10,000 times"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
