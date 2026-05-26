"""Compose the full Table 4 by stitching together synthetic / UCI / UAV
results into one paper-ready LaTeX block.

Reads:
    results/synthetic.csv
    results/uci_gas.csv
    results/uav_swarm_real.csv  (or uav_swarm.csv if real not available)

Writes:
    results/table4_full.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PRETTY = {
    "Centralized MAKER": "Centralized MAKER",
    "D-MAKER": r"\textbf{D-MAKER}",
    "Dempster + Consensus": "Dempster + Consensus",
    "Gradient tracking (DIGing)": "Gradient tracking (DIGing)",
    "Bayesian filtering": "Bayesian filtering",
    "Majority voting": "Majority voting",
}
ORDER = list(PRETTY.keys())


def fmt(x, std=None):
    if pd.isna(x):
        return "N/A"
    if std is not None and not pd.isna(std) and std > 0:
        return f"${x:.3f}\\pm{std:.3f}$"
    return f"{x:.3f}"


def _bold_cell(c: str) -> str:
    """Wrap a cell in \\mathbf for the D-MAKER row.

    Handles three formats:
      - 'N/A'                 -> 'N/A'  (unchanged)
      - '0.840'               -> '$\\mathbf{0.840}$'
      - '$0.840\\pm0.020$'    -> '$\\mathbf{0.840}{\\pm}\\mathbf{0.020}$'
        (\\mathbf only bolds digits, \\pm is rendered separately so the
         result is a properly-typeset bold mean +/- bold std.)
    """
    if c == "N/A":
        return c
    if r"\pm" in c:
        # Strip surrounding dollars and split.
        inner = c.strip("$")
        mean_s, std_s = inner.split(r"\pm")
        return r"$\mathbf{" + mean_s + r"}{\pm}\mathbf{" + std_s + r"}$"
    # Plain numeric cell.
    return r"$\mathbf{" + c.replace("$", "") + r"}$"


def render_block(df: pd.DataFrame, title: str, with_std: bool = True) -> str:
    df = df.set_index("method").reindex(ORDER)
    lines = [r"\multicolumn{6}{c}{" + title + r"}\\", r"\hline"]
    for m in ORDER:
        if m not in df.index:
            continue
        row = df.loc[m]
        if with_std:
            cells = [
                PRETTY[m],
                fmt(row["accuracy"], row.get("accuracy_std", None)),
                fmt(row["f1"], row.get("f1_std", None)),
                fmt(row["brier"], row.get("brier_std", None)),
                fmt(row["wr_separation"], row.get("wr_separation_std", None)),
                fmt(row["traceability"], row.get("traceability_std", None)),
            ]
        else:
            cells = [
                PRETTY[m],
                fmt(row["accuracy"]),
                fmt(row["f1"]),
                fmt(row["brier"]),
                fmt(row["wr_separation"]),
                fmt(row["traceability"]),
            ]
        if m == "D-MAKER":
            cells = [cells[0]] + [_bold_cell(c) for c in cells[1:]]
        lines.append("&".join(cells) + r"\\")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    results = Path(args.results_dir)
    blocks = []

    syn_path = results / "synthetic.csv"
    if syn_path.exists():
        blocks.append(render_block(pd.read_csv(syn_path), "Synthetic dataset"))
    else:
        print(f"  skip {syn_path}")

    uci_path = results / "uci_gas.csv"
    if uci_path.exists():
        blocks.append(render_block(pd.read_csv(uci_path), "UCI gas sensor dataset"))
    else:
        print(f"  skip {uci_path}")

    uav_real = results / "uav_swarm_real.csv"
    uav_dry = results / "uav_swarm.csv"
    uav_path = uav_real if uav_real.exists() else uav_dry
    if uav_path.exists():
        blocks.append(render_block(pd.read_csv(uav_path), "Simulated UAV swarm"))
    else:
        print(f"  skip {uav_path}")

    out_path = results / "table4_full.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks))
    print(f"\nWrote {out_path}\n")
    if out_path.read_text():
        print(out_path.read_text())


if __name__ == "__main__":
    main()
