"""Render the UAV-swarm rows of Table 4 + the scatter plot in Figure 5.

Reads the CSV produced by ``run_uav_swarm.py`` and emits:
    - results/table4_uav_swarm.tex  (LaTeX-ready row block)
    - results/figure_scatter.pdf    (decision quality vs interpretability)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PRETTY = {
    "Centralized MAKER": "Centralized MAKER",
    "D-MAKER": r"\textbf{D-MAKER}",
    "Dempster + Consensus": "Dempster + Consensus",
    "Gradient tracking (DIGing)": "Gradient tracking (DIGing)",
    "Bayesian filtering": "Bayesian filtering",
    "Majority voting": "Majority voting",
}

ORDER = [
    "Centralized MAKER",
    "D-MAKER",
    "Dempster + Consensus",
    "Gradient tracking (DIGing)",
    "Bayesian filtering",
    "Majority voting",
]


def fmt_metric(x: float) -> str:
    if pd.isna(x):
        return "N/A"
    return f"{x:.3f}"


def render_table_block(df: pd.DataFrame) -> str:
    df = df.set_index("method").reindex(ORDER)
    lines = []
    lines.append(r"\multicolumn{6}{c}{Simulated UAV swarm}\\")
    lines.append(r"\hline")
    for m in ORDER:
        row = df.loc[m]
        bold = m == "D-MAKER"
        cells = [
            PRETTY[m],
            fmt_metric(row["accuracy"]),
            fmt_metric(row["f1"]),
            fmt_metric(row["brier"]),
            fmt_metric(row["wr_separation"]),
            fmt_metric(row["traceability"]),
        ]
        if bold:
            cells = [cells[0]] + [r"$\mathbf{" + c + r"}$" if c != "N/A" else c for c in cells[1:]]
        lines.append("&".join(cells) + r"\\")
    return "\n".join(lines)


def plot_scatter(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, row in df.iterrows():
        x = row["accuracy"]
        # Interpretability axis: average of WR_separation and traceability.
        wr = row["wr_separation"] if not pd.isna(row["wr_separation"]) else 0.0
        tr = row["traceability"] if not pd.isna(row["traceability"]) else 0.0
        y = 0.5 * (wr + tr)
        marker = "*" if row["method"] == "D-MAKER" else "o"
        ax.scatter(x, y, s=140 if marker == "*" else 80, marker=marker, label=row["method"])
        ax.annotate(row["method"], (x, y), xytext=(5, 5), textcoords="offset points",
                    fontsize=8)
    ax.set_xlabel("Decision quality (Accuracy)")
    ax.set_ylabel("Interpretability (avg. of W-R Separation and Traceability)")
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(-0.05, 1.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_title("Decision quality vs interpretability (UAV swarm)")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/uav_swarm.csv")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = render_table_block(df)
    (out / "table4_uav_swarm.tex").write_text(table)
    print("\n" + table)
    print(f"\nWrote {out / 'table4_uav_swarm.tex'}")

    plot_scatter(df, out / "figure_scatter.pdf")


if __name__ == "__main__":
    main()
