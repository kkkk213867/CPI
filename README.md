# CPI: Certified Partial Identification

CPI implements threshold decisions for assay transport when finite paired
measurements leave the response function partially identified. It combines
sharp monotone bounds with residual prediction intervals and evaluates accepted
decisions with a separate component-level risk test.

## Installation

Python 3.10 or newer is required. A CPU is sufficient; no GPU, model checkpoint,
database server, or private data is required for the included experiments.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

An optional Conda specification is provided in `environment.yml`. For downloads
in mainland China, the pip installation can use
`--index-url https://mirrors.aliyun.com/pypi/simple/`.

## Reproduction

Run all commands from the repository root. The bundled frozen data allow the
default workflow to run offline. Output files are written under `outputs/`,
separately from immutable inputs and archived reference results.

```sh
python experiments/reproduce.py --mode smoke --workers 2
python experiments/reproduce.py --mode full --workers 4
```

The smoke run uses a small synthetic workload and the full compact PubChem
cohort. It checks the execution path, not the full synthetic findings. The full
run regenerates all 72 synthetic configurations (288 method/configuration
rows), paired target bootstrap intervals, PubChem metrics, provenance
components, and risk-certification/power tables. It compares computed results
with `reference_results/` and raises an error on a mismatch. A third mode,
`--mode archived`, recomputes synthetic summaries from archived simulation
records instead of simulating them again.

Individual stages can also be run directly:

```sh
python experiments/run_synthetic.py --workers 4
python experiments/run_pubchem.py
python experiments/analyze_pubchem.py
python experiments/audit_provenance.py
```

Keep worker counts within available CPU resources. Linear-algebra threads are
limited to one per worker by the reproduction launcher. The launcher does not
automatically occupy every CPU core.

## Included material

| Path | Contents |
|---|---|
| `src/cpi/` | Sharp supported-query bounds, threshold loss, bounded-loss betting test |
| `experiments/` | Synthetic benchmark, PubChem evaluation, bootstrap and provenance analyses |
| `configs/pubchem.json` | Assay pairs, orientation, thresholds, deterministic CID splits |
| `data/pubchem/` | Compressed public CID lists, overlap-filtered measurement columns, provenance fields |
| `data/provenance/` | Label-free query/assay links and assay/document mappings |
| `reference_results/` | Frozen numerical results and simulation records for comparison |
| `tests/` | Mathematical edge cases and reproducibility checks |

The release excludes unrelated exploratory models and historical training
campaigns. ChEMBL and BindingDB are provenance-comparison cohorts here, not
newly rerun efficacy baselines. `historical_risk_candidates.csv` is an archived
diagnostic and is not presented as a freshly reproduced model-training result.

## Statistical interpretation

- Structural bounds require compatible anchor bands and a nondecreasing latent
  transport. Support must contain the entire source-query interval.
- The outer hull contains both structural and residual intervals; it is not
  their intersection. The empirical PubChem band radius does not establish
  simultaneous latent-anchor coverage.
- Seed repeats are averaged within targets. Shared compounds, assays, and
  publications determine connected components before the separate risk test.
- Finite-sample certification requires independent, identically distributed
  components and a policy family fixed before certification outcomes are seen.
  Graph separation alone does not prove this sampling assumption.
- In compatible internal-gap simulations, CPI passes all 12 risk tests and the
  three controls pass none. The six evaluated PubChem targets share one
  component: **no real-data policy passes risk certification**. Target-bootstrap
  intervals there are descriptive, not independent-component confidence bounds.

See [PROTOCOL.md](PROTOCOL.md) for aggregation, data processing, and the exact
scope of reproduction. Software is MIT licensed; external database material
has separate provenance and terms described in
[DATA_SOURCES.md](DATA_SOURCES.md).
