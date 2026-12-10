from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kendalltau
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path("experiments").resolve()))

from common import write_table  # noqa: E402
from cpi.certified import cluster_policy_is_certified, sharp_monotone_bounds  # noqa: E402
from cpi.io import ensure_dir, write_json  # noqa: E402
from common import conformal_quantile, target_parameters  # noqa: E402


ANCHOR_BUDGETS = [5, 10, 20, 50]
CENSOR_RATES = [0.0, 0.3, 0.5]
SUPPORTS = ["dense", "tail_limited", "internal_gap"]
COMPATIBILITY = ["compatible", "misspecified"]
METHODS = [
    "adaptive_residual_support_rejection",
    "censor_aware_support_rejection",
    "adaptive_residual_matched_acceptance",
    "certified_partial_id",
]
RISK_LEVEL = 0.10
DELTA = 0.05
THRESHOLD = 6.5


def response(
    x: np.ndarray,
    target: int,
    world: str,
    compatibility: str,
    support: str,
) -> np.ndarray:
    intercept, slope, jump = target_parameters(target)
    x = np.asarray(x, dtype=float)
    base = intercept + slope * x
    if compatibility == "misspecified":
        return base + 0.55 * np.sin(4.0 * np.pi * x)
    if support == "internal_gap":
        start = 0.36 if world == "early" else 0.56
        return base + jump * np.clip((x - start) / 0.08, 0.0, 1.0)
    if world == "steep":
        return base + jump * np.maximum(x - 0.7, 0.0)
    return base


def sample_anchors(rng: np.random.Generator, budget: int, support: str) -> np.ndarray:
    if support == "dense":
        interior = rng.uniform(0.0, 1.0, max(0, budget - 2))
        return np.sort(np.r_[0.0, interior, 1.0])[:budget]
    if support == "tail_limited":
        interior = rng.uniform(0.0, 0.7, max(0, budget - 2))
        return np.sort(np.r_[0.0, interior, 0.7])[:budget]
    fixed = [0.0, 0.35, 0.65, 1.0]
    remaining = max(0, budget - len(fixed))
    n_left = remaining // 2
    left = rng.uniform(0.0, 0.35, n_left)
    right = rng.uniform(0.65, 1.0, remaining - n_left)
    return np.sort(np.r_[fixed, left, right])[:budget]


def sample_observed_x(rng: np.random.Generator, n: int, support: str) -> np.ndarray:
    if support == "dense":
        return rng.uniform(0.0, 1.0, n)
    if support == "tail_limited":
        return rng.uniform(0.0, 0.7, n)
    choose_left = rng.random(n) < 0.5
    values = np.empty(n)
    values[choose_left] = rng.uniform(0.0, 0.35, choose_left.sum())
    values[~choose_left] = rng.uniform(0.65, 1.0, (~choose_left).sum())
    return values


def decision_metrics(
    lower: np.ndarray,
    upper: np.ndarray,
    valid: np.ndarray,
    truth: np.ndarray,
) -> dict[str, float]:
    hit = valid & (lower >= THRESHOLD)
    nonhit = valid & (upper < THRESHOLD)
    accepted = hit | nonhit
    error = (hit & ~truth) | (nonhit & truth)
    return {
        "acceptance": float(accepted.mean()),
        "error": float(error.mean()),
        "decision_risk": float(error.sum() / accepted.sum()) if accepted.any() else np.nan,
        "true_hit_yield": float((hit & truth).mean()),
        "reassay_rate": float(1.0 - accepted.mean()),
    }


def matched_acceptance_mask(
    lower: np.ndarray,
    upper: np.ndarray,
    target_acceptance_count: int,
) -> np.ndarray:
    hit = lower >= THRESHOLD
    nonhit = upper < THRESHOLD
    decidable = hit | nonhit
    candidates = np.flatnonzero(decidable)
    keep = np.zeros(len(lower), dtype=bool)
    count = min(int(target_acceptance_count), len(candidates))
    if count:
        confidence = np.maximum(lower[candidates] - THRESHOLD, THRESHOLD - upper[candidates])
        chosen = candidates[np.argsort(-confidence, kind="stable")[:count]]
        keep[chosen] = True
    return keep


def simulate_world(
    target: int,
    seed: int,
    anchor_budget: int,
    support: str,
    censor_rate: float,
    compatibility: str,
    world: str,
    n_query: int,
) -> dict[str, dict[str, float]]:
    # The random draw deliberately excludes world: paired completions share all
    # observed anchors, queries, censoring, and noise.
    code = (
        target * 1_000_003
        + seed * 101
        + anchor_budget * 1009
        + int(censor_rate * 100) * 9176
        + {"dense": 0, "tail_limited": 71, "internal_gap": 149}[support]
        + (0 if compatibility == "compatible" else 131)
    )
    rng = np.random.default_rng(code % (2**32 - 1))
    x_anchor = sample_anchors(rng, anchor_budget, support)
    noise_bound = 0.04
    anchor_noise = rng.uniform(-noise_bound, noise_bound, len(x_anchor))
    latent_anchor = response(x_anchor, target, world, compatibility, support)
    y_anchor = latent_anchor + anchor_noise

    x_cal = sample_observed_x(rng, 50, support)
    y_cal = response(x_cal, target, world, compatibility, support) + rng.normal(0.0, 0.025, len(x_cal))
    model = IsotonicRegression(out_of_bounds="clip").fit(x_anchor, y_anchor)
    residual_q = conformal_quantile(np.abs(y_cal - model.predict(x_cal)))

    x_query = rng.uniform(0.0, 1.0, n_query)
    y_query = response(x_query, target, world, compatibility, support) + rng.normal(0.0, 0.025, n_query)
    truth = y_query >= THRESHOLD
    censored = rng.random(n_query) < censor_rate
    radius = np.zeros(n_query)
    radius[censored] = rng.uniform(0.03, 0.12, censored.sum())
    query_lower = np.clip(x_query - radius, 0.0, 1.0)
    query_upper = np.clip(x_query + radius, 0.0, 1.0)

    point = model.predict(x_query)
    residual_lower = point - residual_q
    residual_upper = point + residual_q
    censor_lower = model.predict(query_lower) - residual_q
    censor_upper = model.predict(query_upper) + residual_q
    tau = float(kendalltau(x_anchor, y_anchor).statistic)
    association_valid = bool(np.isfinite(tau) and tau >= 0.3)
    global_support = (
        (query_lower >= float(x_anchor.min()))
        & (query_upper <= float(x_anchor.max()))
        & association_valid
    )

    try:
        structural = sharp_monotone_bounds(
            x_anchor,
            y_anchor - noise_bound,
            y_anchor + noise_bound,
            query_lower,
            query_upper,
        )
        structural_valid = structural.identifiable & association_valid
        certified_lower = np.minimum(censor_lower, structural.lower)
        certified_upper = np.maximum(censor_upper, structural.upper)
    except ValueError:
        structural_valid = np.zeros(n_query, dtype=bool)
        certified_lower = np.full(n_query, np.nan)
        certified_upper = np.full(n_query, np.nan)

    certified = decision_metrics(certified_lower, certified_upper, structural_valid, truth)
    certified_count = int(round(certified["acceptance"] * n_query))
    matched_valid = matched_acceptance_mask(residual_lower, residual_upper, certified_count)
    return {
        "adaptive_residual_support_rejection": decision_metrics(
            residual_lower, residual_upper, global_support, truth
        ),
        "censor_aware_support_rejection": decision_metrics(
            censor_lower, censor_upper, global_support, truth
        ),
        "adaptive_residual_matched_acceptance": decision_metrics(
            residual_lower, residual_upper, matched_valid, truth
        ),
        "certified_partial_id": certified,
    }


def simulate_target(
    target: int,
    seed: int,
    anchor_budget: int,
    support: str,
    censor_rate: float,
    compatibility: str,
    n_query: int,
) -> list[dict[str, object]]:
    if compatibility == "misspecified":
        worlds = ["flat"]
    elif support == "internal_gap":
        worlds = ["early", "late"]
    else:
        worlds = ["flat", "steep"]
    by_world = {
        world: simulate_world(
            target,
            seed,
            anchor_budget,
            support,
            censor_rate,
            compatibility,
            world,
            n_query,
        )
        for world in worlds
    }
    rows = []
    for method in METHODS:
        acceptance = min(by_world[world][method]["acceptance"] for world in worlds)
        error = max(by_world[world][method]["error"] for world in worlds)
        rows.append(
            {
                "target": target,
                "seed": seed,
                "anchor_budget": anchor_budget,
                "support": support,
                "censor_rate": censor_rate,
                "compatibility": compatibility,
                "method": method,
                "acceptance": acceptance,
                "error": error,
                "decision_risk": error / acceptance if acceptance else np.nan,
                "true_hit_yield": min(by_world[world][method]["true_hit_yield"] for world in worlds),
                "reassay_rate": 1.0 - acceptance,
                "world_aggregation": "min_acceptance_max_error_over_shared-observation_completions",
            }
        )
    return rows


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = (
        raw.groupby(
            ["anchor_budget", "support", "censor_rate", "compatibility", "method", "target"],
            as_index=False,
        )
        .agg(
            acceptance=("acceptance", "mean"),
            error=("error", "mean"),
            true_hit_yield=("true_hit_yield", "mean"),
            reassay_rate=("reassay_rate", "mean"),
        )
    )
    rows = []
    for keys, block in target.groupby(
        ["anchor_budget", "support", "censor_rate", "compatibility", "method"]
    ):
        excess = block["error"].to_numpy() - RISK_LEVEL * block["acceptance"].to_numpy()
        certified, log_e, log_threshold = cluster_policy_is_certified(
            excess,
            risk_level=RISK_LEVEL,
            delta=DELTA,
            family_size=len(METHODS),
        )
        acceptance = float(block["acceptance"].mean())
        error = float(block["error"].mean())
        rows.append(
            {
                "anchor_budget": keys[0],
                "support": keys[1],
                "censor_rate": keys[2],
                "compatibility": keys[3],
                "method": keys[4],
                "n_target_clusters": int(block["target"].nunique()),
                "acceptance": acceptance,
                "decision_risk": error / acceptance if acceptance else np.nan,
                "error_mass": error,
                "true_hit_yield": float(block["true_hit_yield"].mean()),
                "reassay_rate": float(block["reassay_rate"].mean()),
                "mean_excess_loss": float(excess.mean()),
                "betting_log_evalue": log_e,
                "betting_log_threshold": log_threshold,
                "risk_certified": certified,
            }
        )
    return target, pd.DataFrame(rows).round(6)


def paired_deltas(target: pd.DataFrame, reps: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(20261202)
    rows = []
    group = ["anchor_budget", "support", "censor_rate", "compatibility"]
    for keys, block in target.groupby(group):
        ours = block[block["method"].eq("certified_partial_id")]
        for baseline in METHODS[:-1]:
            base = block[block["method"].eq(baseline)]
            merged = ours.merge(base, on="target", suffixes=("_ours", "_baseline"))
            for metric, sign in [
                ("acceptance", 1.0),
                ("error", -1.0),
                ("true_hit_yield", 1.0),
            ]:
                delta = sign * (
                    merged[f"{metric}_ours"].to_numpy()
                    - merged[f"{metric}_baseline"].to_numpy()
                )
                draws = rng.integers(0, len(delta), size=(reps, len(delta)))
                boot = delta[draws].mean(axis=1)
                rows.append(
                    {
                        **dict(zip(group, keys)),
                        "baseline": baseline,
                        "metric": metric,
                        "positive_means_certified_pi_better": True,
                        "paired_target_delta": float(delta.mean()),
                        "ci95_low": float(np.quantile(boot, 0.025)),
                        "ci95_high": float(np.quantile(boot, 0.975)),
                        "n_target_clusters": len(delta),
                    }
                )
    return pd.DataFrame(rows).round(6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="2027,2039,2053,2063,2081")
    parser.add_argument("--targets", type=int, default=100)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--table-dir", type=Path, default=Path("outputs/tables"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    table_dir = ensure_dir(args.table_dir)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    budgets = [10] if args.smoke else ANCHOR_BUDGETS
    censor_rates = [0.0, 0.5] if args.smoke else CENSOR_RATES
    targets = min(args.targets, 30) if args.smoke else args.targets
    jobs = [
        (target, seed, budget, support, censor, compatibility)
        for budget in budgets
        for support in SUPPORTS
        for censor in censor_rates
        for compatibility in COMPATIBILITY
        for target in range(targets)
        for seed in seeds
    ]
    blocks = Parallel(n_jobs=args.workers, verbose=10)(
        delayed(simulate_target)(*job, n_query=args.queries) for job in jobs
    )
    raw = pd.DataFrame([row for block in blocks for row in block])
    target, summary = summarize(raw)
    paired = paired_deltas(target)
    suffix = "smoke" if args.smoke else "full"
    write_table(
        summary,
        table_dir / f"synthetic_summary_{suffix}.csv",
        table_dir / f"synthetic_summary_{suffix}.md",
    )
    write_table(
        paired,
        table_dir / f"synthetic_paired_{suffix}.csv",
        table_dir / f"synthetic_paired_{suffix}.md",
    )
    raw.to_csv(out_dir / f"raw_{suffix}.csv.gz", index=False, compression="gzip")
    target.to_csv(out_dir / f"target_{suffix}.csv", index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": suffix,
        "seeds": seeds,
        "targets_per_scenario": targets,
        "queries_per_target": args.queries,
        "anchor_budgets": budgets,
        "support_regimes": SUPPORTS,
        "censor_rates": censor_rates,
        "compatibility": COMPATIBILITY,
        "methods": METHODS,
        "risk_level": RISK_LEVEL,
        "threshold": THRESHOLD,
        "statistical_unit": "simulated target cluster after averaging seed repeats",
        "paired_world_design": "all worlds share anchors, queries, censoring, and noise; only unidentified transport completion changes",
        "matched_acceptance": "residual decisions ranked by label-free threshold margin and truncated to Certified PI accepted count within each paired world",
    }
    write_json(out_dir / f"manifest_{suffix}.json", manifest)
    print(json.dumps(manifest, indent=2))
    focus = summary[
        summary["support"].isin(["tail_limited", "internal_gap"])
        & summary["compatibility"].eq("compatible")
    ]
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
