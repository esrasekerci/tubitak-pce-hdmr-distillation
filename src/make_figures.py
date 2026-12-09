"""Generate publication-quality PDF figures from `results/experiment_results.json`.

Produces three vector PDF figures in `report/figures/` (and copies in `results/`):
  - fig1_tradeoff.pdf      : Interpretability-fidelity Pareto curves on MAGIC & Musk v2.
  - fig2_explanations.pdf  : Global feature importance comparison & agreement summary.
  - fig3_failures.pdf      : Boundary-margin failure profiles & complexity-vs-agreement.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "report" / "figures"

# Clean academic typography and colorblind-safe palette
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

C_TREE = "#1f77b4"   # Blue
C_PCE = "#d95f02"    # Vermilion / Orange
C_SHAP = "#1b9e77"   # Teal / Green
C_TEACH = "#333333"  # Charcoal


def make_fig1_tradeoff(res: dict) -> None:
    """2x2 interpretability-vs-fidelity trade-off curves for MAGIC and Musk v2."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.5), constrained_layout=True)

    datasets = [
        ("magic", "MAGIC Gamma Telescope ($d=10$, $n=19{,}020$)"),
        ("musk", "Musk Version 2 ($d=166$, $n=6{,}598$)"),
    ]

    for row, (ds, title) in enumerate(datasets):
        r = res[ds]
        t_sw = r["tree_sweep"]
        p_sw = r["pce_sweep"]
        ref_d = r["ref_config"]["tree_max_depth"]
        ref_k = r["ref_config"]["pce_n_terms"]

        tx = [x["n_leaves"] for x in t_sw]
        px = [x["n_terms"] for x in p_sw]

        # Left column: Teacher Agreement & Ground-Truth Accuracy
        ax = axes[row, 0]
        ax.plot(tx, [x["agreement"] for x in t_sw], "-o", color=C_TREE, ms=3.5, lw=1.5, label="Tree: Teacher Agr.")
        ax.plot(px, [x["agreement"] for x in p_sw], "-s", color=C_PCE, ms=3.5, lw=1.5, label="PCE-HDMR: Teacher Agr.")
        ax.plot(tx, [x["test_acc"] for x in t_sw], "--o", color=C_TREE, ms=3.0, lw=1.1, alpha=0.7, label="Tree: Test Acc.")
        ax.plot(px, [x["test_acc"] for x in p_sw], "--s", color=C_PCE, ms=3.0, lw=1.1, alpha=0.7, label="PCE-HDMR: Test Acc.")
        ax.axhline(
            r["teacher"]["test_acc"],
            color=C_TEACH,
            ls=":",
            lw=1.2,
            label=f"Teacher Acc. ({r['teacher']['test_acc']:.3f})",
        )

        # Highlight reference operating points
        ref_t = next(x for x in t_sw if x["max_depth"] == ref_d)
        ref_p = next(x for x in p_sw if x["n_terms"] == ref_k)
        ax.scatter([ref_t["n_leaves"]], [ref_t["agreement"]], marker="*", s=85, color=C_TREE, edgecolor="k", zorder=5)
        ax.scatter([ref_p["n_terms"]], [ref_p["agreement"]], marker="*", s=85, color=C_PCE, edgecolor="k", zorder=5)

        ax.set_xscale("log")
        ax.set_ylabel("Agreement / Accuracy")
        ax.set_title(f"({chr(97 + 2*row)}) {title}", loc="left", fontweight="bold", fontsize=8.8)
        if row == 1:
            ax.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
        if row == 0:
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, ncol=1, fontsize=6.8)
        else:
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, ncol=1, fontsize=6.8)

        # Right column: Logit R^2 (fidelity in log-odds space)
        ax2 = axes[row, 1]
        ax2.plot(tx, [x["logit_r2"] for x in t_sw], "-o", color=C_TREE, ms=3.5, lw=1.5, label="Distilled Tree ($R^2_{\\mathrm{logit}}$)")
        ax2.plot(px, [x["logit_r2"] for x in p_sw], "-s", color=C_PCE, ms=3.5, lw=1.5, label="Sparse PCE-HDMR ($R^2_{\\mathrm{logit}}$)")
        ax2.scatter([ref_t["n_leaves"]], [ref_t["logit_r2"]], marker="*", s=85, color=C_TREE, edgecolor="k", zorder=5, label=f"Ref. Tree ($d={ref_d}, L={ref_t['n_leaves']}$)")
        ax2.scatter([ref_p["n_terms"]], [ref_p["logit_r2"]], marker="*", s=85, color=C_PCE, edgecolor="k", zorder=5, label=f"Ref. PCE ($K={ref_k}$)")

        ax2.set_xscale("log")
        ax2.set_ylabel("Logit Fidelity ($R^2_{\\mathrm{logit}}$)")
        ax2.set_title(f"({chr(97 + 2*row + 1)}) Log-Odds Approximation Fidelity", loc="left", fontweight="bold", fontsize=8.8)
        if row == 1:
            ax2.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
        ax2.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.8)

    out_pdf = FIG_DIR / "fig1_tradeoff.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig1_tradeoff.pdf")
    plt.close(fig)


def make_fig2_explanations(res: dict) -> None:
    """Side-by-side global explanation comparison on MAGIC (all 10) + agreement summary."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05), constrained_layout=True)

    # Left panel: MAGIC all 10 features sorted by TreeSHAP importance
    ax = axes[0]
    r_m = res["magic"]
    feats = r_m["dataset"]["feature_names"]
    imp_t = np.array(r_m["reference"]["tree"]["importance"])
    imp_p = np.array(r_m["reference"]["pce"]["sobol_ST_norm"])
    imp_s = np.array(r_m["reference"]["shap"]["importance"])

    order = np.argsort(imp_s)  # ascending so top feature is at top of horizontal bar chart
    y = np.arange(len(feats))
    h = 0.26

    ax.barh(y + h, imp_s[order], height=h, color=C_SHAP, label="Teacher TreeSHAP")
    ax.barh(y, imp_p[order], height=h, color=C_PCE, label="PCE-HDMR ($\\tilde{S}_{T_j}$)")
    ax.barh(y - h, imp_t[order], height=h, color=C_TREE, label="Distilled Tree")

    ax.set_yticks(y)
    ax.set_yticklabels([feats[i] for i in order])
    ax.set_xlabel("Normalized Global Feature Importance")
    ax.set_title("(a) MAGIC ($d=10$): Global Feature Attributions", loc="left", fontweight="bold", fontsize=8.8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)

    # Right panel: Pairwise agreement metrics MAGIC vs. Musk v2
    ax2 = axes[1]
    pairs = ["tree_vs_pce", "tree_vs_shap", "pce_vs_shap"]
    pair_labels = ["Tree vs.\nPCE-HDMR", "Tree vs.\nTreeSHAP", "PCE-HDMR vs.\nTreeSHAP"]
    x = np.arange(len(pairs))
    w = 0.18

    m_rho = [res["magic"]["reference"]["agreements"][p]["spearman_rho"] for p in pairs]
    m_cos = [res["magic"]["reference"]["agreements"][p]["cosine_sim"] for p in pairs]
    u_rho = [res["musk"]["reference"]["agreements"][p]["spearman_rho"] for p in pairs]
    u_cos = [res["musk"]["reference"]["agreements"][p]["cosine_sim"] for p in pairs]

    b1 = ax2.bar(x - 1.5 * w, m_rho, width=w, color="#2b8cbe", label="MAGIC: Spearman $\\rho$")
    b2 = ax2.bar(x - 0.5 * w, m_cos, width=w, color="#74a9cf", hatch="//", edgecolor="white", label="MAGIC: Cosine Sim.")
    b3 = ax2.bar(x + 0.5 * w, u_rho, width=w, color="#e34a33", label="Musk v2: Spearman $\\rho$")
    b4 = ax2.bar(x + 1.5 * w, u_cos, width=w, color="#fdbb84", hatch="//", edgecolor="white", label="Musk v2: Cosine Sim.")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.3,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(pair_labels)
    ax2.set_ylim(0.0, 1.20)
    ax2.set_ylabel("Agreement Score")
    ax2.set_title("(b) Explanation Agreement: MAGIC vs. Musk v2", loc="left", fontweight="bold", fontsize=8.8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.6, ncol=2)

    out_pdf = FIG_DIR / "fig2_explanations.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig2_explanations.pdf")
    plt.close(fig)


def make_fig3_failures(res: dict) -> None:
    """Failure diagnostics: (a) margin-stratified disagreement, (b) complexity vs SHAP rho."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)

    # Left: Margin-stratified disagreement rate
    ax = axes[0]
    bins = np.arange(1, 6)
    m_tree = [b["disagreement_rate"] * 100 for b in res["magic"]["reference"]["tree"]["margin_failures"]]
    m_pce = [b["disagreement_rate"] * 100 for b in res["magic"]["reference"]["pce"]["margin_failures"]]
    u_tree = [b["disagreement_rate"] * 100 for b in res["musk"]["reference"]["tree"]["margin_failures"]]
    u_pce = [b["disagreement_rate"] * 100 for b in res["musk"]["reference"]["pce"]["margin_failures"]]

    ax.plot(bins, m_tree, "-o", color=C_TREE, lw=1.5, ms=4.0, label="MAGIC: Tree ($d=5$)")
    ax.plot(bins, m_pce, "-s", color=C_PCE, lw=1.5, ms=4.0, label="MAGIC: PCE ($K=32$)")
    ax.plot(bins, u_tree, "--o", color=C_TREE, lw=1.3, ms=3.8, alpha=0.75, label="Musk v2: Tree ($d=6$)")
    ax.plot(bins, u_pce, "--s", color=C_PCE, lw=1.3, ms=3.8, alpha=0.75, label="Musk v2: PCE ($K=80$)")

    ax.set_xticks(bins)
    ax.set_xticklabels(["Q1\n(Boundary)", "Q2", "Q3", "Q4", "Q5\n(High Conf.)"])
    ax.set_xlabel("Teacher Confidence Quintile $|z_T(\\mathbf{x})|$")
    ax.set_ylabel("Student–Teacher Disagreement (%)")
    ax.set_title("(a) Disagreement Concentrated Near Boundary", loc="left", fontweight="bold", fontsize=8.8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)

    # Right: Spearman rho vs TreeSHAP across complexity sweep
    ax2 = axes[1]
    for ds, ls, lbl_prefix in [("magic", "-", "MAGIC"), ("musk", "--", "Musk v2")]:
        t_sw = res[ds]["tree_sweep"]
        p_sw = res[ds]["pce_sweep"]
        ax2.plot(
            [x["n_leaves"] for x in t_sw],
            [x["spearman_vs_shap"] for x in t_sw],
            f"{ls}o",
            color=C_TREE,
            lw=1.4,
            ms=3.5,
            alpha=1.0 if ds == "magic" else 0.75,
            label=f"{lbl_prefix}: Tree",
        )
        ax2.plot(
            [x["n_terms"] for x in p_sw],
            [x["spearman_vs_shap"] for x in p_sw],
            f"{ls}s",
            color=C_PCE,
            lw=1.4,
            ms=3.5,
            alpha=1.0 if ds == "magic" else 0.75,
            label=f"{lbl_prefix}: PCE-HDMR",
        )

    ax2.set_xscale("log")
    ax2.set_ylim(0.1, 1.0)
    ax2.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
    ax2.set_ylabel("Spearman $\\rho$ vs. Teacher TreeSHAP")
    ax2.set_title("(b) Explanation Alignment Across Complexity", loc="left", fontweight="bold", fontsize=8.8)
    ax2.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=6.8)

    out_pdf = FIG_DIR / "fig3_failures.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig3_failures.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    make_fig1_tradeoff(res)
    make_fig2_explanations(res)
    make_fig3_failures(res)
    print(f"Generated 3 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
