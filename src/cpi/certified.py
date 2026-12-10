from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SharpBounds:
    lower: np.ndarray
    upper: np.ndarray
    identifiable: np.ndarray


def _validated_anchors(
    x_anchor: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x_anchor, dtype=float).ravel()
    lo = np.asarray(y_lower, dtype=float).ravel()
    hi = np.asarray(y_upper, dtype=float).ravel()
    if not (len(x) == len(lo) == len(hi)) or len(x) == 0:
        raise ValueError("Anchor arrays must be non-empty and have equal length")
    if not (np.isfinite(x).all() and np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Anchor arrays must be finite")
    if np.any(lo > hi):
        raise ValueError("Every anchor lower bound must not exceed its upper bound")

    order = np.argsort(x, kind="stable")
    x, lo, hi = x[order], lo[order], hi[order]
    unique_x = np.unique(x)
    grouped_lo = np.asarray([lo[x == value].max() for value in unique_x])
    grouped_hi = np.asarray([hi[x == value].min() for value in unique_x])
    if np.any(grouped_lo > grouped_hi):
        raise ValueError("Duplicate anchors have incompatible outcome intervals")
    if np.any(np.maximum.accumulate(grouped_lo) > grouped_hi):
        raise ValueError("Anchor intervals are incompatible with a nondecreasing transport")
    return unique_x, grouped_lo, grouped_hi


def sharp_monotone_bounds(
    x_anchor: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    query_lower: np.ndarray,
    query_upper: np.ndarray | None = None,
) -> SharpBounds:
    """Sharp bounds for a nondecreasing response with interval-valued anchors.

    A query is certified only when its full source interval is inside observed
    anchor support. Outside that support, monotonicity alone gives no finite
    two-sided response bound.
    """

    x, lo, hi = _validated_anchors(x_anchor, y_lower, y_upper)
    qlo = np.asarray(query_lower, dtype=float).ravel()
    qhi = qlo.copy() if query_upper is None else np.asarray(query_upper, dtype=float).ravel()
    if len(qlo) != len(qhi):
        raise ValueError("Query lower and upper arrays must have equal length")
    if np.any(qlo > qhi):
        raise ValueError("Every query lower bound must not exceed its upper bound")

    lower = np.full(len(qlo), np.nan)
    upper = np.full(len(qlo), np.nan)
    identifiable = np.isfinite(qlo) & np.isfinite(qhi) & (qlo >= x[0]) & (qhi <= x[-1])
    prefix_lower = np.maximum.accumulate(lo)
    suffix_upper = np.minimum.accumulate(hi[::-1])[::-1]
    for idx in np.flatnonzero(identifiable):
        left = np.searchsorted(x, qlo[idx], side="right") - 1
        right = np.searchsorted(x, qhi[idx], side="left")
        lower[idx] = prefix_lower[left]
        upper[idx] = suffix_upper[right]
        if lower[idx] > upper[idx]:
            lower[idx] = np.nan
            upper[idx] = np.nan
            identifiable[idx] = False
    return SharpBounds(lower=lower, upper=upper, identifiable=identifiable)


def worst_case_threshold_loss(
    decision: np.ndarray,
    outcome_lower: np.ndarray,
    outcome_upper: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Worst-case binary decision loss over every compatible outcome.

    Decisions are +1 for hit, -1 for non-hit, and 0 for abstention. A hit is
    true when the latent outcome is at least ``threshold``.
    """

    decision = np.asarray(decision, dtype=int)
    lo = np.asarray(outcome_lower, dtype=float)
    hi = np.asarray(outcome_upper, dtype=float)
    if not (decision.shape == lo.shape == hi.shape):
        raise ValueError("Decision and outcome-bound arrays must have equal shape")
    if np.any(lo > hi):
        raise ValueError("Outcome lower bounds must not exceed upper bounds")
    loss = np.zeros(decision.shape, dtype=float)
    loss[(decision == 1) & (lo < threshold)] = 1.0
    loss[(decision == -1) & (hi >= threshold)] = 1.0
    if np.any(~np.isin(decision, [-1, 0, 1])):
        raise ValueError("Decisions must be -1, 0, or 1")
    return loss


def cluster_betting_log_evalue(
    excess_losses: np.ndarray,
    risk_level: float,
    n_bets: int = 1000,
) -> float:
    """Mixture betting e-value for H0: E[excess_loss] >= 0.

    ``excess_losses`` must lie in ``[-risk_level, 1-risk_level]``. Clusters
    must be independent and identically distributed; observations inside one cluster may be arbitrarily
    dependent because each input value is already a cluster aggregate.
    """

    z = np.asarray(excess_losses, dtype=float).ravel()
    if not np.isfinite(z).all():
        raise ValueError("Cluster excess losses must all be finite")
    if not 0 < risk_level < 1:
        raise ValueError("risk_level must lie in (0, 1)")
    if n_bets < 1:
        raise ValueError("n_bets must be positive")
    if not len(z):
        return float("-inf")
    tolerance = 1e-12
    if np.any(z < -risk_level - tolerance) or np.any(z > 1.0 - risk_level + tolerance):
        raise ValueError("Cluster excess losses are outside their bounded range")

    evidence = -z
    max_bet = 1.0 / (1.0 - risk_level)
    bets = np.linspace(max_bet / n_bets, max_bet, n_bets)
    log_wealth = np.full(n_bets, -np.inf)
    for idx, bet in enumerate(bets):
        factors = 1.0 + bet * evidence
        if np.all(factors > 0):
            log_wealth[idx] = float(np.log(factors).sum())
    finite = np.isfinite(log_wealth)
    if not finite.any():
        return float("-inf")
    maximum = float(log_wealth[finite].max())
    return maximum + float(np.log(np.exp(log_wealth[finite] - maximum).sum())) - np.log(n_bets)


def cluster_policy_is_certified(
    excess_losses: np.ndarray,
    risk_level: float,
    delta: float = 0.05,
    family_size: int = 1,
    n_bets: int = 1000,
) -> tuple[bool, float, float]:
    """Bonferroni-valid certification for a fixed finite policy family."""

    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0, 1)")
    if family_size < 1:
        raise ValueError("family_size must be positive")
    log_e = cluster_betting_log_evalue(excess_losses, risk_level, n_bets=n_bets)
    log_threshold = float(np.log(family_size / delta))
    return bool(log_e >= log_threshold), log_e, log_threshold
