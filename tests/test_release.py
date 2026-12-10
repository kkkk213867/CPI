import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpi.certified import cluster_betting_log_evalue, sharp_monotone_bounds
from run_pubchem import frozen_fraction, conformal_quantile
from audit_provenance import mapping_from_tokens

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_data_checksums():
    checksums = json.loads((ROOT/'data/checksums.json').read_text())
    assert checksums
    for name, expected in checksums.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_component_cannot_be_dropped(bad):
    with pytest.raises(ValueError, match='finite'):
        cluster_betting_log_evalue(np.array([-0.1, bad]), 0.1)


def test_duplicate_anchor_intersection():
    b = sharp_monotone_bounds(np.array([0, 0, 1]), np.array([0, .1, 1]),
                             np.array([.3, .2, 1]), np.array([0]))
    assert b.lower[0] == .1
    assert b.upper[0] == .2


def test_query_partly_outside_support_is_not_retained():
    b = sharp_monotone_bounds(np.array([0, 1]), np.array([0, 1]),
                             np.array([0, 1]), np.array([-.1]), np.array([.5]))
    assert not b.identifiable[0]


def test_small_calibration_rank_is_infinite():
    assert np.isinf(conformal_quantile(np.array([.1, .2]), .1))


def test_hash_split_is_deterministic():
    a = frozen_fraction(2027, 'CHEMBL206', 1)
    assert 0 <= a < 1
    assert a == frozen_fraction(2027, 'CHEMBL206', 1)
    assert a != frozen_fraction(2039, 'CHEMBL206', 1)


def test_shared_provenance_links_transitively():
    mapping = mapping_from_tokens({'a': {'x'}, 'b': {'x', 'y'}, 'c': {'y'}, 'd': {'z'}})
    assert mapping['a'] == mapping['c']
    assert mapping['a'] != mapping['d']


def test_reference_findings_are_not_relabelled():
    s = pd.read_csv(ROOT/'reference_results/synthetic_summary_full.csv')
    gap = s[s.compatibility.eq('compatible') & s.support.eq('internal_gap')]
    assert len(s) == 288
    assert gap[gap.method.eq('certified_partial_id')].risk_certified.sum() == 12
    assert not gap[~gap.method.eq('certified_partial_id')].risk_certified.any()
    p = pd.read_csv(ROOT/'reference_results/pubchem_certification.csv')
    assert not p.familywise_certified.any()
