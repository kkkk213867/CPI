# Reproduction protocol

## Synthetic paired worlds

The full benchmark uses anchor budgets 5, 10, 20, and 50; dense, tail-limited,
and internal-gap support; source-censoring rates 0, 0.3, and 0.5; and compatible
or nonmonotone responses. There are 100 generated targets, five seeds
(`2027, 2039, 2053, 2063, 2081`), and 200 queries per target/seed/configuration.
The activity threshold is 6.5. All methods share observed anchors, calibration
samples, query draws, and noise. Internal-gap calibration inputs avoid the gap
while queries can enter it; standard exchangeable split-conformal coverage is
not established for that design.

For each target and seed, the paired-world envelope uses the larger accepted
error mass and smaller acceptance. Seeds are averaged within target before
certification and bootstrap resampling. Four policies form the tested family,
with risk budget 0.10, family-wise error level 0.05, and 1,000 fixed bet sizes.
Paired bootstrap intervals use 10,000 resamples of targets. Point-residual
controls use exact simulated source inputs under censoring; the censor-aware
gate and CPI use interval-valued inputs. The matched residual control is ranked
by a label-free threshold margin and retains CPI's count within each world.

## PubChem processing

Seven directed assay pairs are specified in `configs/pubchem.json`; six yield
25 valid target/seed cells. The seventh has no paired quantitative outcomes.
Each compressed concise extract retains the original row order and three
columns: CID, activity name, and activity value in micromolar units. Only CIDs
in the preselected source/reference support overlap are retained. Filtering by
positive concentration and AC50/IC50/Potency occurs in the evaluation script,
followed by median aggregation per CID. Activity is `6 - log10(value_uM)`.

The Potency field is used because PubChem concise exports use it for the
description-level concentration readout. It is not treated as a new endpoint.
The score and fit are computed from disjoint subsets assigned by the first
eight SHA-256 bytes of `seed|target_chembl_id|CID`, using 60/20/20 fractions.
At least five observations are required in each subset. Thresholds are 6 and 7.
The residual quantile is the split-conformal order statistic; an unavailable
rank gives an infinite interval. The band radius is the larger of the residual
quantile and the empirical monotonicity-compatibility radius.

Interval coverage/width use each method's own finite retained set. Acceptance
is accepted labels per query; decision risk is accepted errors per accepted
label; error mass is accepted errors per query. A zero-acceptance policy has
undefined conditional risk. Cell means, target-paired differences, and
component-weighted risk use different averaging orders and can differ.

## Provenance and certification

The compact query-link table contains no activity labels or model predictions.
The assay/document table contains public database identifiers and publication
provenance. It replaces a large SQL join without changing the document-choice
order (DOI, PMID, patent, then document identifier). These extracts reproduce
the component audit; they do not retrain earlier ChEMBL/BindingDB predictors.

PubChem description extracts retain only database provider and PMID references.
Provider links are a sensitivity analysis; the primary graph uses shared CIDs,
AIDs, and PMID cross-references. The six evaluated targets belong to one CID
component. PMID links are provenance proxies and may include background
references. A graph component is a statistical unit, not proof of independence.

The certificate averages seeds within target, then targets within component,
and tests `E[error_mass] / E[acceptance] < 0.10` for six fixed policy/threshold
combinations at family-wise level 0.05. Complete finite masses and positive
acceptance are required. Power resampling is post-hoc planning, not additional
confirmatory evidence. One real component is insufficient to estimate a
component-bootstrap distribution; the power table preserves this as missing.

## Release adaptations

Scientific calculations, seeds, and result values are preserved from the
experiment implementation. Package names and output paths are normalized;
database inputs are compact read-only extracts. Nonfinite component losses now
raise an error rather than being silently omitted. This validation does not
change finite-input results. Runtime metadata record only relative artifact
paths; no development-machine paths or historical execution logs are included.

`data/checksums.json` checks release data bytes. `data/source_records.json`
records original public concise-export hashes and retained row counts. The
filtered release files have different hashes from full upstream exports.
Live upstream downloads may change; use the bundled snapshot for exact
numerical reproduction. The default workflow does not contact external APIs.
