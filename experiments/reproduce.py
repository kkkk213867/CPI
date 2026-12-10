"""Offline reproduction with numerical comparison to frozen results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Set before importing array libraries or starting worker subprocesses.
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *arguments: str) -> None:
    subprocess.run([sys.executable, f'experiments/{script}.py', *arguments], cwd=ROOT, check=True)


def compare(actual: Path, reference: Path) -> None:
    left, right = pd.read_csv(actual), pd.read_csv(reference)
    if set(left.columns) != set(right.columns):
        raise AssertionError(f'Column mismatch: {actual.name}')
    keys = [c for c in ['dataset', 'policy_split', 'relation_set', 'anchor_budget', 'support',
                       'censor_rate', 'compatibility', 'threshold', 'task', 'method', 'baseline',
                       'metric', 'target_chembl_id', 'seed', 'assumed_independent_components']
            if c in left.columns]
    if keys:
        left = left.sort_values(keys).reset_index(drop=True)
        right = right.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[right.columns], right, check_dtype=False, rtol=1e-6, atol=1e-6)


def check_inputs() -> None:
    records = json.loads((ROOT/'data/checksums.json').read_text())
    for name, expected in records.items():
        path = ROOT/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input checksum mismatch: {name}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'full', 'archived'], default='smoke')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    os.chdir(ROOT)
    check_inputs()
    report = {'mode': args.mode, 'checked_input_files': len(json.loads((ROOT/'data/checksums.json').read_text())), 'comparisons': []}
    if args.mode == 'archived':
        from run_synthetic import summarize, paired_deltas
        raw = pd.read_csv('reference_results/synthetic_raw.csv.gz')
        target, summary = summarize(raw)
        tables = ROOT/'outputs/tables'
        tables.mkdir(parents=True, exist_ok=True)
        summary.to_csv(tables/'synthetic_summary_full.csv', index=False)
        paired_deltas(target).to_csv(tables/'synthetic_paired_full.csv', index=False)
    else:
        options = ['--workers', str(args.workers)]
        if args.mode == 'smoke':
            options += ['--smoke', '--targets', '4', '--queries', '30', '--seeds', '2027,2039']
        run('run_synthetic', *options)
    run('run_pubchem')
    run('analyze_pubchem')
    run('audit_provenance')
    names = ['pubchem_cohort', 'pubchem_intervals', 'pubchem_decisions', 'pubchem_paired',
             'provenance_components', 'pubchem_certification', 'pubchem_power']
    if args.mode != 'smoke':
        names += ['synthetic_summary_full', 'synthetic_paired_full']
    for name in names:
        compare(ROOT/'outputs/tables'/f'{name}.csv', ROOT/'reference_results'/f'{name}.csv')
        report['comparisons'].append(name)
    for name in ['interval_target_seed_metrics.csv', 'decision_target_seed_metrics.csv']:
        compare(ROOT/'outputs/pubchem'/name, ROOT/'reference_results'/name)
        report['comparisons'].append(name)
    if args.mode != 'smoke':
        synthetic = pd.read_csv(ROOT/'outputs/tables/synthetic_summary_full.csv')
        gap = synthetic[synthetic.support.eq('internal_gap') & synthetic.compatibility.eq('compatible')]
        passed = gap.groupby('method').risk_certified.sum()
        assert passed['certified_partial_id'] == 12
        assert passed.drop('certified_partial_id').eq(0).all()
        assert len(synthetic) == 288
    certificate = pd.read_csv(ROOT/'outputs/tables/pubchem_certification.csv')
    assert not certificate.familywise_certified.any()
    report['status'] = 'passed'
    (ROOT/'outputs/reproduction_check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
