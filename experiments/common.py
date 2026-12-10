from pathlib import Path
import numpy as np
import pandas as pd


def target_parameters(target: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(10_000 + target)
    return 5.75 + rng.normal(0.0, 0.03), 0.38 + rng.uniform(0.0, 0.08), 1.8 + rng.uniform(0.0, 0.5)


def conformal_quantile(values: np.ndarray, alpha: float = 0.1) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    rank = min(len(values) - 1, max(0, int(np.ceil((len(values) + 1) * (1.0 - alpha))) - 1))
    return float(values[rank])


def write_table(table: pd.DataFrame, out_csv: Path, out_md: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    md = table.copy()
    percent_cols = [c for c in md.columns if c.endswith("_pct") or c.endswith("_frac")]
    for col in percent_cols:
        md[col] = md[col].map(lambda x: "" if pd.isna(x) else f"{100 * x:.1f}%")
    for col in md.select_dtypes(include=["float"]).columns:
        if col not in percent_cols:
            md[col] = md[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
    headers = list(md.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in md.iterrows():
        values = ["" if pd.isna(row[col]) else str(row[col]) for col in headers]
        lines.append("| " + " | ".join(values) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
