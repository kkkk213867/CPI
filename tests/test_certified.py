import numpy as np
import pytest

from cpi.certified import (
    cluster_betting_log_evalue,
    cluster_policy_is_certified,
    sharp_monotone_bounds,
    worst_case_threshold_loss,
)


def test_sharp_exact_anchor_bounds_and_support():
    bounds = sharp_monotone_bounds(
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 3.0, 5.0]),
        np.array([1.0, 3.0, 5.0]),
        np.array([0.5, -0.1, 1.0]),
        np.array([1.5, 0.5, 1.0]),
    )
    assert np.allclose(bounds.lower[[0, 2]], [1.0, 3.0])
    assert np.allclose(bounds.upper[[0, 2]], [5.0, 3.0])
    assert bounds.identifiable.tolist() == [True, False, True]


def test_interval_anchor_bounds_are_sharp_envelopes():
    bounds = sharp_monotone_bounds(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 3.0, 4.0]),
        np.array([0.5]),
    )
    assert bounds.lower[0] == 0.0
    assert bounds.upper[0] == 3.0


def test_global_support_gate_does_not_resolve_internal_gap():
    bounds = sharp_monotone_bounds(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.array([0.5]),
    )
    assert bounds.identifiable[0]
    assert bounds.lower[0] == 0.0
    assert bounds.upper[0] == 1.0
    loss = worst_case_threshold_loss(
        np.array([-1, 0, 1]),
        np.repeat(bounds.lower, 3),
        np.repeat(bounds.upper, 3),
        threshold=0.5,
    )
    assert loss.tolist() == [1.0, 0.0, 1.0]


def test_rejecting_every_internal_gap_is_not_acceptance_maximal():
    bounds = sharp_monotone_bounds(
        np.array([0.0, 0.4, 0.6, 1.0]),
        np.array([0.0, 0.2, 0.3, 1.0]),
        np.array([0.0, 0.2, 0.3, 1.0]),
        np.array([0.5]),
    )
    assert bounds.identifiable[0]
    assert bounds.upper[0] == 0.3
    assert worst_case_threshold_loss(
        np.array([-1]), bounds.lower, bounds.upper, threshold=0.5
    ).item() == 0.0


def test_incompatible_anchor_intervals_are_rejected():
    with pytest.raises(ValueError, match="nondecreasing"):
        sharp_monotone_bounds(
            np.array([0.0, 1.0]),
            np.array([2.0, 0.0]),
            np.array([3.0, 1.0]),
            np.array([0.5]),
        )


def test_worst_case_threshold_loss():
    loss = worst_case_threshold_loss(
        np.array([1, 1, -1, -1, 0]),
        np.array([7.0, 5.0, 5.0, 6.5, -np.inf]),
        np.array([8.0, 8.0, 5.9, 8.0, np.inf]),
        threshold=6.0,
    )
    assert loss.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]


def test_betting_evalue_accumulates_safe_cluster_evidence():
    z = np.full(100, -0.08)
    log_e = cluster_betting_log_evalue(z, risk_level=0.1)
    assert log_e > np.log(20.0)
    certified, _, threshold = cluster_policy_is_certified(z, 0.1, delta=0.05)
    assert certified
    assert threshold == pytest.approx(np.log(20.0))


def test_family_correction_raises_certification_threshold():
    z = np.full(50, -0.05)
    _, _, one = cluster_policy_is_certified(z, 0.1, family_size=1)
    _, _, ten = cluster_policy_is_certified(z, 0.1, family_size=10)
    assert ten - one == pytest.approx(np.log(10.0))
