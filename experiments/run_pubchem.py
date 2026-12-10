from __future__ import annotations

import argparse
import hashlib
import gzip
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import sys

sys.path.insert(0, str(Path("experiments").resolve()))

from common import write_table  # noqa: E402
from cpi.certified import sharp_monotone_bounds
from cpi.io import ensure_dir, write_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_fraction(seed: int, target: str, cid: int) -> float:
    token = f"{seed}|{target}|{cid}".encode("ascii")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    return value / 2**64


def download_cids(aid: int, cache_dir: Path) -> set[int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"aid_{aid}_cids.json"
    compressed = cache_dir / f"aid_{aid}_cids.json.gz"
    if compressed.exists():
        payload = json.loads(gzip.decompress(compressed.read_bytes()))
    elif path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/cids/JSON"
        request = Request(url, headers={"User-Agent": "CPI-reproduction/1.0"})
        with urlopen(request, timeout=180) as response:
            path.write_bytes(response.read())
        payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("InformationList", {}).get("Information", [])
    return {int(cid) for record in records for cid in record.get("CID", [])}


def download_concise(aid: int, cids: set[int], cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    compact = cache_dir / f"aid_{aid}_concise.csv.gz"
    if compact.exists():
        return compact
    prior = sorted(cache_dir.glob(f"aid_{aid}_overlap_*_concise.csv"))
    if prior:
        return prior[0]
    path = cache_dir / f"aid_{aid}_concise.csv"
    if path.exists():
        return path
    # PubChem currently ignores the CID filter on the concise endpoint. Request
    # each AID once, then restrict to the pre-frozen overlap locally.
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/concise/CSV"
    request = Request(url, headers={"User-Agent": "CPI-reproduction/1.0"})
    with urlopen(request, timeout=300) as response:
        path.write_bytes(response.read())
    return path


def load_activity(
    aid: int,
    cids: set[int],
    allowed_names: set[str],
    cache_dir: Path,
) -> tuple[pd.DataFrame, Path]:
    path = download_concise(aid, cids, cache_dir)
    frame = pd.read_csv(path, low_memory=False)
    required = {"CID", "Activity Value [uM]", "Activity Name"}
    if not required.issubset(frame.columns):
        raise ValueError(f"AID {aid} is missing concise columns: {sorted(required - set(frame.columns))}")
    frame["CID"] = pd.to_numeric(frame["CID"], errors="coerce")
    frame["activity_um"] = pd.to_numeric(frame["Activity Value [uM]"], errors="coerce")
    frame["activity_name"] = frame["Activity Name"].astype(str).str.upper().str.strip()
    frame = frame[
        frame["CID"].notna()
        & frame["activity_um"].gt(0)
        & frame["activity_name"].isin(allowed_names)
        & frame["CID"].isin(cids)
    ].copy()
    frame["CID"] = frame["CID"].astype(int)
    frame["pactivity"] = 6.0 - np.log10(frame["activity_um"].to_numpy(dtype=float))
    collapsed = frame.groupby("CID", as_index=False)["pactivity"].median()
    return collapsed, path


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    if not len(values):
        return float("nan")
    rank = int(math.ceil((len(values) + 1) * (1.0 - alpha)))
    if rank > len(values):
        return float("inf")
    return float(values[rank - 1])


def compatible_band_radius(x: np.ndarray, y: np.ndarray, base_radius: float) -> float:
    grouped = (
        pd.DataFrame({"x": x, "y": y})
        .groupby("x", as_index=False)
        .agg(y_min=("y", "min"), y_max=("y", "max"))
        .sort_values("x")
    )
    prior_max = np.maximum.accumulate(grouped["y_max"].to_numpy(dtype=float))
    downward_violation = np.max(prior_max - grouped["y_min"].to_numpy(dtype=float))
    return float(max(base_radius, downward_violation / 2.0 + 1e-12))


def evaluate_method(
    target: str,
    seed: int,
    method: str,
    y_true: np.ndarray,
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    valid: np.ndarray,
    thresholds: list[float],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    finite = valid & np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    coverage = finite & (y_true >= lower) & (y_true <= upper)
    interval = {
        "target_chembl_id": target,
        "seed": seed,
        "method": method,
        "n_test": len(y_true),
        "interval_retention": float(finite.mean()),
        "coverage90": float(coverage[finite].mean()) if finite.any() else np.nan,
        "median_width": float(np.median((upper - lower)[finite])) if finite.any() else np.nan,
        "mae": float(np.mean(np.abs(point[finite] - y_true[finite]))) if finite.any() else np.nan,
    }
    decisions = []
    for threshold in thresholds:
        hit = finite & (lower >= threshold)
        nonhit = finite & (upper < threshold)
        accepted = hit | nonhit
        truth = y_true >= threshold
        error = (hit & ~truth) | (nonhit & truth)
        decisions.append(
            {
                "target_chembl_id": target,
                "seed": seed,
                "method": method,
                "threshold": threshold,
                "n_test": len(y_true),
                "decision_acceptance": float(accepted.mean()),
                "decision_risk": float(error.sum() / accepted.sum()) if accepted.any() else np.nan,
                "true_hit_yield": float((hit & truth).mean()),
                "reassay_rate": float(1.0 - accepted.mean()),
            }
        )
    return interval, decisions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pubchem.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/pubchem"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/pubchem"))
    parser.add_argument("--table-dir", type=Path, default=Path("outputs/tables"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("status") != "FROZEN_BEFORE_LABEL_ACCESS" or config.get("labels_opened_at_freeze") is not False:
        raise ValueError("Confirmatory config is not marked as frozen before label access")
    out_dir = ensure_dir(args.out_dir)
    table_dir = ensure_dir(args.table_dir)
    allowed_names = {str(value).upper() for value in config["activity_names"]}
    # PubChem concise exports label the description-level AC50/IC50 readout as
    # "Potency". The cohort was frozen from readouts marked ac=true.
    allowed_names.add("POTENCY")
    alpha = float(config["conformal_alpha"])
    thresholds = [float(value) for value in config["decision_thresholds"]]
    raw_hashes = {}
    interval_rows = []
    decision_rows = []
    cohort_rows = []

    for pair in config["cohort"]:
        source_cids = download_cids(int(pair["source_aid"]), args.cache_dir)
        reference_cids = download_cids(int(pair["reference_aid"]), args.cache_dir)
        overlap_cids = source_cids & reference_cids
        source, source_path = load_activity(int(pair["source_aid"]), overlap_cids, allowed_names, args.cache_dir)
        reference, reference_path = load_activity(int(pair["reference_aid"]), overlap_cids, allowed_names, args.cache_dir)
        raw_hashes[str(source_path)] = sha256_file(source_path)
        raw_hashes[str(reference_path)] = sha256_file(reference_path)
        paired = source.merge(reference, on="CID", suffixes=("_source", "_reference"))
        cohort_rows.append(
            {
                "target_chembl_id": pair["target_chembl_id"],
                "source_aid": pair["source_aid"],
                "reference_aid": pair["reference_aid"],
                "source_quantitative_cids": len(source),
                "reference_quantitative_cids": len(reference),
                "paired_quantitative_cids": len(paired),
            }
        )
        for seed in config["split"]["seeds"]:
            fractions = paired["CID"].map(lambda cid: frozen_fraction(int(seed), pair["target_chembl_id"], int(cid)))
            train = paired[fractions < 0.6]
            calibration = paired[(fractions >= 0.6) & (fractions < 0.8)]
            test = paired[fractions >= 0.8]
            if min(len(train), len(calibration), len(test)) < 5:
                continue
            x_train = train["pactivity_source"].to_numpy(dtype=float)
            y_train = train["pactivity_reference"].to_numpy(dtype=float)
            model = IsotonicRegression(out_of_bounds="clip").fit(x_train, y_train)
            x_cal = calibration["pactivity_source"].to_numpy(dtype=float)
            y_cal = calibration["pactivity_reference"].to_numpy(dtype=float)
            residual_q = conformal_quantile(np.abs(y_cal - model.predict(x_cal)), alpha)
            if not np.isfinite(residual_q):
                continue
            x_test = test["pactivity_source"].to_numpy(dtype=float)
            y_test = test["pactivity_reference"].to_numpy(dtype=float)
            residual_point = model.predict(x_test)
            residual_lower = residual_point - residual_q
            residual_upper = residual_point + residual_q
            radius = compatible_band_radius(x_train, y_train, residual_q)
            structural = sharp_monotone_bounds(
                x_train,
                y_train - radius,
                y_train + radius,
                x_test,
            )
            structural_point = (structural.lower + structural.upper) / 2.0
            hull_lower = np.minimum(residual_lower, structural.lower)
            hull_upper = np.maximum(residual_upper, structural.upper)
            hull_point = (hull_lower + hull_upper) / 2.0
            methods = {
                "isotonic_residual_conformal": (
                    residual_point,
                    residual_lower,
                    residual_upper,
                    np.ones(len(test), dtype=bool),
                ),
                "sharp_monotone_partial_id": (
                    structural_point,
                    structural.lower,
                    structural.upper,
                    structural.identifiable,
                ),
                "certified_partial_id_hull": (
                    hull_point,
                    hull_lower,
                    hull_upper,
                    structural.identifiable,
                ),
            }
            for method, values in methods.items():
                interval, decisions = evaluate_method(
                    pair["target_chembl_id"], int(seed), method, y_test, *values, thresholds
                )
                interval.update(
                    {
                        "n_train": len(train),
                        "n_calibration": len(calibration),
                        "residual_quantile": residual_q,
                        "compatible_anchor_radius": radius,
                    }
                )
                interval_rows.append(interval)
                decision_rows.extend(decisions)

    cohort = pd.DataFrame(cohort_rows)
    intervals = pd.DataFrame(interval_rows)
    decisions = pd.DataFrame(decision_rows)
    interval_summary = (
        intervals.groupby("method", as_index=False)
        .agg(
            n_target_seed=("target_chembl_id", "size"),
            n_targets=("target_chembl_id", "nunique"),
            interval_retention_mean=("interval_retention", "mean"),
            interval_retention_std=("interval_retention", "std"),
            coverage90_mean=("coverage90", "mean"),
            coverage90_std=("coverage90", "std"),
            median_width_mean=("median_width", "mean"),
            median_width_std=("median_width", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
    )
    decision_summary = (
        decisions.groupby(["threshold", "method"], as_index=False)
        .agg(
            n_target_seed=("target_chembl_id", "size"),
            n_targets=("target_chembl_id", "nunique"),
            decision_acceptance_mean=("decision_acceptance", "mean"),
            decision_acceptance_std=("decision_acceptance", "std"),
            decision_risk_mean=("decision_risk", "mean"),
            decision_risk_std=("decision_risk", "std"),
            true_hit_yield_mean=("true_hit_yield", "mean"),
            reassay_rate_mean=("reassay_rate", "mean"),
        )
    )
    write_table(cohort, table_dir / "pubchem_cohort.csv", table_dir / "pubchem_cohort.md")
    write_table(interval_summary.round(6), table_dir / "pubchem_intervals.csv", table_dir / "pubchem_intervals.md")
    write_table(decision_summary.round(6), table_dir / "pubchem_decisions.csv", table_dir / "pubchem_decisions.md")
    intervals.to_csv(out_dir / "interval_target_seed_metrics.csv", index=False)
    decisions.to_csv(out_dir / "decision_target_seed_metrics.csv", index=False)
    write_json(
        out_dir / "manifest.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config": str(args.config),
            "config_sha256": sha256_file(args.config),
            "labels_opened": True,
            "raw_file_sha256": raw_hashes,
            "statistical_unit": "target; seed repeats are not independent targets",
            "claim_boundary": config["claim_boundary"],
            "tables": ["pubchem_cohort", "pubchem_intervals", "pubchem_decisions"],
        },
    )
    print(cohort.to_string(index=False))
    print(interval_summary.round(6).to_string(index=False))
    print(decision_summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
