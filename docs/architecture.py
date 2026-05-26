"""Render a top-level architecture diagram for the D-MAKER reproduction package.

Run:
    python -m dmaker.docs.architecture
or simply:
    python docs/architecture.py

Writes ``architecture.png`` next to this module.  The diagram is a
software-only block layout showing how the modules under ``core/``,
``topology/``, ``inference/``, ``datasets/``, ``train/``, and
``airsim_integration/`` flow into ``experiments/`` and produce ``results/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def render(out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")

    style = dict(boxstyle="round,pad=0.4", linewidth=1.5)

    def box(x, y, w, h, text, fc, ec="black"):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, fc=fc, ec=ec, **style))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=10, fontfamily="monospace")

    # Layer 1: data sources (left column)
    box(0.2, 6.5, 2.6, 1.0, "datasets/synthetic\n(L=8 Dirichlet)", "#cfe8ff")
    box(0.2, 5.2, 2.6, 1.0, "datasets/uci_gas\n(UCI #224)", "#cfe8ff")
    box(0.2, 3.9, 2.6, 1.0, "train/data_loader\n(CIFAR-vehicle)", "#cfe8ff")
    box(0.2, 2.6, 2.6, 1.0, "airsim_integration/\ngeometric_renderer", "#cfe8ff")
    box(0.2, 1.3, 2.6, 1.0, "airsim_integration/\ncollect_multiview", "#cfe8ff")
    ax.text(1.5, 0.7, "data sources", ha="center", va="center",
            fontsize=11, fontstyle="italic")

    # Layer 2: inference + topology + per-UAV models (middle-left)
    box(3.2, 6.5, 2.4, 1.0, "inference/\nextract_evidence", "#fff3b0")
    box(3.2, 5.2, 2.4, 1.0, "inference/\nreliability", "#fff3b0")
    box(3.2, 3.9, 2.4, 1.0, "topology/graph\n+ jamming", "#fff3b0")
    box(3.2, 2.6, 2.4, 1.0, "train/resnet\n+ train_resnet18", "#fff3b0")
    ax.text(4.4, 0.7, "evidence + topology",
            ha="center", va="center", fontsize=11, fontstyle="italic")

    # Layer 3: core fusion algorithms
    box(6.0, 6.5, 2.6, 1.0, "core/maker\n(centralized)", "#ffd6a5")
    box(6.0, 5.2, 2.6, 1.0, "core/d_maker\n(distributed)", "#ffadad")
    box(6.0, 3.9, 2.6, 1.0, "core/dempster_consensus\ncore/diging", "#ffd6a5")
    box(6.0, 2.6, 2.6, 1.0, "core/bayesian_filter\ncore/majority_vote", "#ffd6a5")
    box(6.0, 1.3, 2.6, 1.0, "core/bpa\n(BPA arithmetic)", "#ffd6a5")
    ax.text(7.3, 0.7, "fusion + arithmetic",
            ha="center", va="center", fontsize=11, fontstyle="italic")

    # Layer 4: experiments + eval
    box(9.0, 6.5, 3.6, 1.0, "experiments/run_synthetic\nexperiments/run_uci_gas", "#caffbf")
    box(9.0, 5.2, 3.6, 1.0, "experiments/run_uav_swarm\nrun_uav_swarm_geometric", "#caffbf")
    box(9.0, 3.9, 3.6, 1.0, "experiments/run_ablation\nexperiments/run_scalability", "#caffbf")
    box(9.0, 2.6, 3.6, 1.0, "experiments/plot_*\n(Figures 1, 4, 5, 6, 7)", "#caffbf")
    box(9.0, 1.3, 3.6, 1.0, "eval/metrics + eval/stats\n(Brier, W-R Sep, Wilcoxon)", "#caffbf")
    ax.text(10.8, 0.7, "experiments + reporting",
            ha="center", va="center", fontsize=11, fontstyle="italic")

    # Connector arrows
    arrowprops = dict(arrowstyle="->", lw=1.0, color="0.4")
    for y in (7.0, 5.7, 4.4, 3.1, 1.8):
        ax.annotate("", xy=(3.2, y), xytext=(2.8, y), arrowprops=arrowprops)
        ax.annotate("", xy=(6.0, y), xytext=(5.6, y), arrowprops=arrowprops)
        ax.annotate("", xy=(9.0, y), xytext=(8.6, y), arrowprops=arrowprops)

    # Title
    ax.text(6.5, 7.85,
            "D-MAKER reproduction package - module layout",
            ha="center", va="bottom", fontsize=14, fontweight="bold")

    # Legend
    legend_handles = [
        mpatches.Patch(facecolor="#cfe8ff", label="Data sources"),
        mpatches.Patch(facecolor="#fff3b0", label="Evidence + topology"),
        mpatches.Patch(facecolor="#ffd6a5", label="Fusion algorithms (baselines)"),
        mpatches.Patch(facecolor="#ffadad", label="D-MAKER (this paper)"),
        mpatches.Patch(facecolor="#caffbf", label="Experiments + reporting"),
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.05), ncol=5, frameon=False, fontsize=9)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    here = Path(__file__).parent
    render(here / "architecture.png")
