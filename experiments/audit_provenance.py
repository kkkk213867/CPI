from __future__ import annotations

import argparse
import json
import math
import gzip
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("experiments").resolve()))

from common import write_table  # noqa: E402
from cpi.certified import cluster_policy_is_certified  # noqa: E402
from cpi.io import ensure_dir, write_json  # noqa: E402
from run_pubchem import load_activity  # noqa: E402


RISK_LEVEL = 0.10
DELTA = 0.05
FROZEN_METHODS = [
    "isotonic_residual_conformal",
    "sharp_monotone_partial_id",
    "certified_partial_id_hull",
]
FROZEN_THRESHOLDS = [6.0, 7.0]
FAMILY_SIZE = len(FROZEN_METHODS) * len(FROZEN_THRESHOLDS)


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {str(value): str(value) for value in values}

    def find(self, value: str) -> str:
        value = str(value)
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def mapping(self) -> dict[str, str]:
        return {value: self.find(value) for value in self.parent}


def mapping_from_tokens(target_tokens: dict[str, set[str]]) -> dict[str, str]:
    uf = UnionFind(target_tokens)
    owners: dict[str, list[str]] = defaultdict(list)
    for target, tokens in target_tokens.items():
        for token in tokens:
            owners[token].append(target)
    for targets in owners.values():
        for target in targets[1:]:
            uf.union(targets[0], target)
    return uf.mapping()


def component_summary(
    dataset: str,
    split: str,
    relation: str,
    target_tokens: dict[str, set[str]],
) -> tuple[dict[str, object], dict[str, str]]:
    mapping = mapping_from_tokens(target_tokens)
    sizes = pd.Series(mapping).value_counts()
    token_counts: dict[str, int] = defaultdict(int)
    for tokens in target_tokens.values():
        for token in tokens:
            token_counts[token] += 1
    shared = {token for token, count in token_counts.items() if count > 1}
    affected = sum(bool(tokens & shared) for tokens in target_tokens.values())
    row = {
        "dataset": dataset,
        "policy_split": split,
        "relation_set": relation,
        "n_targets": len(target_tokens),
        "n_unique_provenance_tokens": len(token_counts),
        "n_shared_provenance_tokens": len(shared),
        "n_affected_targets": affected,
        "n_connected_components": len(sizes),
        "largest_component_targets": int(sizes.max()),
        "singleton_components": int((sizes == 1).sum()),
    }
    return row, mapping


def chunks(values: list[str], size: int = 900) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def chembl_assay_provenance(db_path: Path, assay_ids: set[str]) -> dict[str, dict[str, str]]:
    frame = pd.read_csv(db_path, dtype=str).fillna("")
    rows: dict[str, dict[str, str]] = {}
    for record in frame[frame.assay_id.isin(assay_ids)].itertuples(index=False):
        if record.doi:
            document = f"doi:{record.doi.strip().lower()}"
        elif record.pubmed_id:
            document = f"pmid:{record.pubmed_id}"
        elif record.patent_id:
            document = f"patent:{record.patent_id.strip().upper()}"
        elif record.document_id:
            document = f"chembl_doc:{record.document_id}"
        else:
            document = ""
        rows[record.assay_id] = {"document": document}
    return rows


def chembl_audit(predictions: Path, db_path: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, str]]]:
    columns = [
        "dataset",
        "policy_split",
        "target_chembl_id",
        "query_id",
        "source_assay",
        "reference_assay",
    ]
    raw = pd.read_csv(predictions, usecols=columns, dtype=str).drop_duplicates()
    assay_ids = set(raw["source_assay"].dropna()) | set(raw["reference_assay"].dropna())
    assay_provenance = chembl_assay_provenance(db_path, assay_ids)
    rows = []
    full_mappings: dict[tuple[str, str], dict[str, str]] = {}
    for (dataset, split), block in raw.groupby(["dataset", "policy_split"], dropna=False):
        target_query: dict[str, set[str]] = defaultdict(set)
        target_assay: dict[str, set[str]] = defaultdict(set)
        target_document: dict[str, set[str]] = defaultdict(set)
        for record in block.itertuples(index=False):
            target = str(record.target_chembl_id)
            target_query[target].add(f"query:{dataset}:{record.query_id}")
            for assay in [record.source_assay, record.reference_assay]:
                if pd.isna(assay):
                    continue
                assay = str(assay)
                target_assay[target].add(f"assay:{assay}")
                document = assay_provenance.get(assay, {}).get("document", "")
                if document:
                    target_document[target].add(f"document:{document}")
        targets = set(target_query) | set(target_assay) | set(target_document)
        levels = {
            "query": {target: target_query[target] for target in targets},
            "query+assay": {
                target: target_query[target] | target_assay[target] for target in targets
            },
            "query+assay+publication": {
                target: target_query[target] | target_assay[target] | target_document[target]
                for target in targets
            },
        }
        for relation, tokens in levels.items():
            row, mapping = component_summary(str(dataset), str(split), relation, tokens)
            rows.append(row)
            if relation == "query+assay+publication":
                full_mappings[(str(dataset), str(split))] = mapping
    return pd.DataFrame(rows), full_mappings


def load_cids(path: Path) -> set[int]:
    compressed = path.with_suffix(path.suffix + ".gz")
    payload = json.loads(gzip.decompress(compressed.read_bytes())) if compressed.exists() else json.loads(path.read_text(encoding="utf-8"))
    information = payload["InformationList"]["Information"]
    return {int(cid) for entry in information for cid in entry.get("CID", [])}


def pubchem_description(aid: int, cache_dir: Path) -> dict:
    path = cache_dir / f"aid_{aid}_description.json"
    if not path.exists():
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/description/JSON"
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.load(response)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_pubchem_provenance(payload: dict) -> tuple[str, set[str]]:
    description = payload["PC_AssayContainer"][0]["assay"]["descr"]
    source = str(description.get("aid_source", {}).get("db", {}).get("name", "unknown"))
    pmids = {
        f"pmid:{xref['xref']['pmid']}"
        for xref in description.get("xref", [])
        if "pmid" in xref.get("xref", {})
    }
    return source, pmids


def pubchem_audit(config_path: Path, cache_dir: Path) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    allowed_names = {str(value).upper() for value in config["activity_names"]} | {"POTENCY"}
    target_query: dict[str, set[str]] = defaultdict(set)
    target_assay: dict[str, set[str]] = defaultdict(set)
    target_publication: dict[str, set[str]] = defaultdict(set)
    target_source: dict[str, set[str]] = defaultdict(set)
    detail = []
    for pair in config["cohort"]:
        target = str(pair["target_chembl_id"])
        source_aid, reference_aid = int(pair["source_aid"]), int(pair["reference_aid"])
        support_overlap = load_cids(cache_dir / f"aid_{source_aid}_cids.json") & load_cids(
            cache_dir / f"aid_{reference_aid}_cids.json"
        )
        source_activity, _ = load_activity(source_aid, support_overlap, allowed_names, cache_dir)
        reference_activity, _ = load_activity(reference_aid, support_overlap, allowed_names, cache_dir)
        paired_cids = set(source_activity["CID"]) & set(reference_activity["CID"])
        target_query[target] |= {f"cid:{cid}" for cid in paired_cids}
        for aid in [source_aid, reference_aid]:
            target_assay[target].add(f"aid:{aid}")
            source, pmids = parse_pubchem_provenance(pubchem_description(aid, cache_dir))
            target_source[target].add(f"provider:{source}")
            target_publication[target] |= pmids
        detail.append(
            {
                "target_chembl_id": target,
                "source_aid": source_aid,
                "reference_aid": reference_aid,
                "n_support_overlap_cids": len(support_overlap),
                "n_paired_quantitative_cids": len(paired_cids),
                "providers": ";".join(sorted(token.removeprefix("provider:") for token in target_source[target])),
                "n_pubmed_xrefs": len(target_publication[target]),
            }
        )
    targets = set(target_query)
    levels = {
        "query_CID": {target: target_query[target] for target in targets},
        "query_CID+assay_AID": {
            target: target_query[target] | target_assay[target] for target in targets
        },
        "query_CID+assay_AID+PubMed_xref": {
            target: target_query[target] | target_assay[target] | target_publication[target]
            for target in targets
        },
        "query_CID+assay_AID+PubMed_xref+provider_sensitivity": {
            target: target_query[target]
            | target_assay[target]
            | target_publication[target]
            | target_source[target]
            for target in targets
        },
    }
    rows = []
    mappings = {}
    for relation, tokens in levels.items():
        row, mapping = component_summary("PubChem", "frozen_confirmatory", relation, tokens)
        rows.append(row)
        mappings[relation] = mapping
    return pd.DataFrame(rows), mappings["query_CID+assay_AID+PubMed_xref"], pd.DataFrame(detail)


def aggregate_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    data = decisions.copy()
    data["error_mass"] = data["decision_acceptance"] * data["decision_risk"].fillna(0.0)
    return (
        data.groupby(["threshold", "target_chembl_id", "method"], as_index=False)
        .agg(acceptance=("decision_acceptance", "mean"), error_mass=("error_mass", "mean"))
    )


def certification_table(decisions: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    target = aggregate_decisions(decisions)
    rows = []
    for (threshold, method), block in target.groupby(["threshold", "method"]):
        block = block.copy()
        block["component"] = block["target_chembl_id"].map(mapping)
        if block["component"].isna().any():
            missing = sorted(block.loc[block["component"].isna(), "target_chembl_id"].unique())
            raise ValueError(f"Missing provenance mapping for {missing}")
        component = block.groupby("component", as_index=False)[["acceptance", "error_mass"]].mean()
        excess = component["error_mass"].to_numpy() - RISK_LEVEL * component["acceptance"].to_numpy()
        certified, log_e, log_threshold = cluster_policy_is_certified(
            excess,
            risk_level=RISK_LEVEL,
            delta=DELTA,
            family_size=FAMILY_SIZE,
        )
        acceptance = float(component["acceptance"].mean())
        error_mass = float(component["error_mass"].mean())
        rows.append(
            {
                "threshold": threshold,
                "method": method,
                "n_evaluated_targets": len(block),
                "n_independent_provenance_components": len(component),
                "component_macro_acceptance": acceptance,
                "component_macro_decision_risk": error_mass / acceptance if acceptance else np.nan,
                "risk_budget": RISK_LEVEL,
                "betting_log_evalue": log_e,
                "familywise_log_threshold": log_threshold,
                "family_size": FAMILY_SIZE,
                "familywise_delta": DELTA,
                "familywise_certified": certified,
            }
        )
    return pd.DataFrame(rows)


def logmeanexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum, axis=axis) + np.log(
        np.mean(np.exp(values - maximum), axis=axis)
    )


def bootstrap_certification_power(
    excess: np.ndarray,
    sample_size: int,
    reps: int,
    rng: np.random.Generator,
    n_bets: int = 1000,
) -> float:
    excess = np.asarray(excess, dtype=float)
    probabilities = np.repeat(1.0 / len(excess), len(excess))
    counts = rng.multinomial(sample_size, probabilities, size=reps)
    bets = np.linspace(1.0 / ((1.0 - RISK_LEVEL) * n_bets), 1.0 / (1.0 - RISK_LEVEL), n_bets)
    factors = 1.0 + (-excess[:, None]) * bets[None, :]
    log_factor = np.log(factors)
    log_wealth = counts @ log_factor
    log_e = logmeanexp(log_wealth, axis=1)
    return float(np.mean(log_e >= math.log(FAMILY_SIZE / DELTA)))


def power_table(decisions: pd.DataFrame, mapping: dict[str, str], reps: int) -> pd.DataFrame:
    target = aggregate_decisions(decisions)
    block = target[
        target["threshold"].eq(6.0) & target["method"].eq("certified_partial_id_hull")
    ].copy()
    block["component"] = block["target_chembl_id"].map(mapping)
    component = block.groupby("component", as_index=False)[["acceptance", "error_mass"]].mean()
    target_excess = block["error_mass"].to_numpy() - RISK_LEVEL * block["acceptance"].to_numpy()
    component_excess = component["error_mass"].to_numpy() - RISK_LEVEL * component["acceptance"].to_numpy()
    observed_acceptance = float(block["acceptance"].mean())
    rng = np.random.default_rng(20261202)
    rows = []
    provenance_estimable = len(component_excess) >= 2
    for n in [6, 10, 20, 30, 50, 75, 100, 150, 200, 225, 250, 275, 300, 500, 750, 1000]:
        empirical_power = bootstrap_certification_power(target_excess, n, reps, rng)
        provenance_power = (
            bootstrap_certification_power(component_excess, n, reps, rng)
            if provenance_estimable
            else np.nan
        )
        best_excess = np.repeat(-RISK_LEVEL * observed_acceptance, n)
        best_certified, best_log_e, threshold = cluster_policy_is_certified(
            best_excess, RISK_LEVEL, DELTA, FAMILY_SIZE
        )
        rows.append(
            {
                "assumed_independent_components": n,
                "target_independence_sensitivity_power": empirical_power,
                "empirical_provenance_component_bootstrap_power": provenance_power,
                "provenance_component_power_estimable": provenance_estimable,
                "zero_error_best_case_certified": best_certified,
                "zero_error_best_case_log_evalue": best_log_e,
                "familywise_log_threshold": threshold,
                "bootstrap_reps": reps,
                "observed_target_count": len(block),
                "observed_provenance_component_count": len(component),
                "observed_acceptance": observed_acceptance,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("data/provenance/query_links.csv.gz"))
    parser.add_argument("--chembl-db", type=Path, default=Path("data/provenance/assay_documents.csv.gz"), help="Compact assay-to-document export; not a database file")
    parser.add_argument("--pubchem-config", type=Path, default=Path("configs/pubchem.json"))
    parser.add_argument("--pubchem-cache", type=Path, default=Path("data/pubchem"))
    parser.add_argument("--pubchem-results", type=Path, default=Path("outputs/pubchem"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/provenance"))
    parser.add_argument("--table-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    table_dir = ensure_dir(args.table_dir)
    chembl, _ = chembl_audit(args.predictions, args.chembl_db)
    pubchem, pubchem_mapping, pubchem_detail = pubchem_audit(args.pubchem_config, args.pubchem_cache)
    provenance = pd.concat([chembl, pubchem], ignore_index=True).round(6)
    decisions = pd.read_csv(args.pubchem_results / "decision_target_seed_metrics.csv")
    certification = certification_table(decisions, pubchem_mapping).round(6)
    power = power_table(decisions, pubchem_mapping, args.bootstrap_reps).round(6)

    write_table(provenance, table_dir / "provenance_components.csv", table_dir / "provenance_components.md")
    write_table(certification, table_dir / "pubchem_certification.csv", table_dir / "pubchem_certification.md")
    write_table(power, table_dir / "pubchem_power.csv", table_dir / "pubchem_power.md")
    pubchem_detail.to_csv(out_dir / "pubchem_assay_provenance.csv", index=False)
    provenance.to_csv(out_dir / "provenance_components.csv", index=False)
    certification.to_csv(out_dir / "pubchem_certification.csv", index=False)
    power.to_csv(out_dir / "pubchem_power.csv", index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "risk_budget": RISK_LEVEL,
        "familywise_delta": DELTA,
        "frozen_policy_family_size": FAMILY_SIZE,
        "statistical_unit": "connected target component after shared query/CID, assay, and publication provenance union",
        "seed_handling": "seed repeats averaged within target before any risk certification",
        "pubchem_publication_boundary": "PubChem PMID xrefs are a conservative provenance proxy and may include background references",
        "power_boundary": "post-hoc bootstrap planning analysis, not confirmatory evidence",
        "tables": ["provenance_components", "pubchem_certification", "pubchem_power"],
    }
    write_json(out_dir / "manifest.json", manifest)
    print(provenance.to_string(index=False))
    print(certification.to_string(index=False))
    print(power.to_string(index=False))


if __name__ == "__main__":
    main()
