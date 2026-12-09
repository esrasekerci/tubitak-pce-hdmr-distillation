"""Generate publication-quality IEEE figures with 5-fold CV uncertainty bands.

Produces three vector PDF figures in `report/figures/` (and copies in `results/`):
  - fig1_tradeoff.pdf      : 5-fold mean +/- 1 SD Pareto curves (Agreement, Accuracy, Logit R^2).
  - fig2_explanations.pdf  : 5-fold mean +/- 1 SD feature attributions (MAGIC) & agreement bars.
  - fig3_failures.pdf      : OOF margin-stratified disagreement & 5-fold complexity-vs-SHAP rho.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import REPORT_FIG_DIR, RESULTS_DIR

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

C_TREE = "#1f77b4"
C_PCE = "#d95f02"
C_SHAP = "#1b9e77"
C_TEACH = "#333333"


def _arr(sweep: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    mean = np.array([row[key]["mean"] for row in sweep], dtype=np.float64)
    std = np.array([row[key]["std"] for row in sweep], dtype=np.float64)
    return mean, std


def make_fig1_tradeoff(res: dict) -> None:
    """2x2 5-fold CV Pareto curves with +/- 1 SD shaded bands."""
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.35), constrained_layout=True)
    datasets = [
        ("magic", "MAGIC Gamma Telescope ($d=10$, 5-fold CV)"),
        ("musk", "Musk Version 2 ($d=166$, 5-fold CV)"),
    ]

    for row, (ds, title) in enumerate(datasets):
        r = res[ds]
        t_sw = r["tree_sweep"]
        p_sw = r["pce_sweep"]
        ref_d = r["ref_config"]["tree_max_depth"]
        ref_k = r["ref_config"]["pce_n_terms"]

        tx, _ = _arr(t_sw, "n_leaves")
        px, _ = _arr(p_sw, "n_terms")

        t_agr, t_agr_s = _arr(t_sw, "agreement")
        p_agr, p_agr_s = _arr(p_sw, "agreement")
        t_acc, t_acc_s = _arr(t_sw, "test_acc")
        p_acc, p_acc_s = _arr(p_sw, "test_acc")

        ax = axes[row, 0]
        ax.plot(tx, t_agr, "-o", color=C_TREE, ms=3.2, lw=1.4, label="Tree: Teacher Agr.")
        ax.fill_between(tx, t_agr - t_agr_s, t_agr + t_agr_s, color=C_TREE, alpha=0.14)
        ax.plot(px, p_agr, "-s", color=C_PCE, ms=3.2, lw=1.4, label="PCE-HDMR: Teacher Agr.")
        ax.fill_between(px, p_agr - p_agr_s, p_agr + p_agr_s, color=C_PCE, alpha=0.14)

        ax.plot(tx, t_acc, "--o", color=C_TREE, ms=2.8, lw=1.0, alpha=0.75, label="Tree: Test Acc.")
        ax.plot(px, p_acc, "--s", color=C_PCE, ms=2.8, lw=1.0, alpha=0.75, label="PCE-HDMR: Test Acc.")

        t_mean = r["teacher"]["test_acc"]["mean"]
        ax.axhline(t_mean, color=C_TEACH, ls=":", lw=1.2, label=f"Teacher Acc. ({t_mean:.3f})")

        ref_t = next(x for x in t_sw if int(round(x["max_depth"]["mean"])) == ref_d)
        ref_p = next(x for x in p_sw if int(round(x["n_terms"]["mean"])) == ref_k)
        ax.scatter([ref_t["n_leaves"]["mean"]], [ref_t["agreement"]["mean"]], marker="*", s=80, color=C_TREE, edgecolor="k", zorder=5)
        ax.scatter([ref_p["n_terms"]["mean"]], [ref_p["agreement"]["mean"]], marker="*", s=80, color=C_PCE, edgecolor="k", zorder=5)

        ax.set_xscale("log")
        ax.set_ylabel("Agreement / Accuracy")
        ax.set_title(f"({chr(97 + 2*row)}) {title}", loc="left", fontweight="bold")
        if row == 1:
            ax.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

        # Right panel: Logit R^2 + PCE analytical LOO Q^2
        ax2 = axes[row, 1]
        t_r2, t_r2_s = _arr(t_sw, "logit_r2")
        p_r2, p_r2_s = _arr(p_sw, "logit_r2")
        p_q2, _ = _arr(p_sw, "loo_q2")

        ax2.plot(tx, t_r2, "-o", color=C_TREE, ms=3.2, lw=1.4, label="Distilled Tree ($R^2_{\\mathrm{logit}}$)")
        ax2.fill_between(tx, t_r2 - t_r2_s, t_r2 + t_r2_s, color=C_TREE, alpha=0.14)
        ax2.plot(px, p_r2, "-s", color=C_PCE, ms=3.2, lw=1.4, label="PCE-HDMR Test ($R^2_{\\mathrm{logit}}$)")
        ax2.fill_between(px, p_r2 - p_r2_s, p_r2 + p_r2_s, color=C_PCE, alpha=0.14)
        ax2.plot(px, p_q2, ":^", color="#8c2d04", ms=2.6, lw=1.0, alpha=0.8, label="PCE-HDMR Analytical $Q^2_{\\mathrm{LOO}}$")

        ax2.scatter([ref_t["n_leaves"]["mean"]], [ref_t["logit_r2"]["mean"]], marker="*", s=80, color=C_TREE, edgecolor="k", zorder=5)
        ax2.scatter([ref_p["n_terms"]["mean"]], [ref_p["logit_r2"]["mean"]], marker="*", s=80, color=C_PCE, edgecolor="k", zorder=5)

        ax2.set_xscale("log")
        ax2.set_ylabel("Log-Odds Fidelity ($R^2_{\\mathrm{logit}}$)")
        ax2.set_title(f"({chr(97 + 2*row + 1)}) Logit Fidelity and Analytical $Q^2_{{\\mathrm{{LOO}}}}$", loc="left", fontweight="bold")
        if row == 1:
            ax2.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    out_pdf = REPORT_FIG_DIR / "fig1_tradeoff.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig1_tradeoff.pdf")
    plt.close(fig)


def make_fig2_explanations(res: dict) -> None:
    """5-fold mean +/- 1 SD feature attributions (MAGIC) & pairwise agreement summary."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), constrained_layout=True)

    # Left: MAGIC all 10 features with 5-fold error bars
    ax = axes[0]
    r_m = res["magic"]
    feats = r_m["dataset"]["feature_names"]
    imp = r_m["reference"]["importance_mean"]
    imp_t, std_t = np.array(imp["tree"]), np.array(imp["tree_std"])
    imp_p, std_p = np.array(imp["pce"]), np.array(imp["pce_std"])
    imp_s, std_s = np.array(imp["shap"]), np.array(imp["shap_std"])

    order = np.argsort(imp_s)
    y = np.arange(len(feats))
    h = 0.26

    ax.barh(y + h, imp_s[order], xerr=std_s[order], height=h, color=C_SHAP, capsize=1.5, error_kw={"lw": 0.7}, label="Teacher TreeSHAP")
    ax.barh(y, imp_p[order], xerr=std_p[order], height=h, color=C_PCE, capsize=1.5, error_kw={"lw": 0.7}, label="PCE-HDMR ($\\tilde{S}_{T_j}$)")
    ax.barh(y - h, imp_t[order], xerr=std_t[order], height=h, color=C_TREE, capsize=1.5, error_kw={"lw": 0.7}, label="Distilled Tree")

    ax.set_yticks(y)
    ax.set_yticklabels([feats[i] for i in order])
    ax.set_xlabel("Normalized Global Importance (5-fold mean $\\pm$ SD)")
    ax.set_title("(a) MAGIC ($d=10$): Global Feature Attributions", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    # Right: Pairwise agreement metrics MAGIC vs Musk v2 with 5-fold error bars
    ax2 = axes[1]
    pairs = ["tree_vs_pce", "tree_vs_shap", "pce_vs_shap"]
    pair_labels = ["Tree vs.\nPCE-HDMR", "Tree vs.\nTreeSHAP", "PCE-HDMR vs.\nTreeSHAP"]
    x = np.arange(len(pairs))
    w = 0.18

    m_rho = [res["magic"]["reference"]["agreements"][p]["spearman_rho"]["mean"] for p in pairs]
    m_rho_s = [res["magic"]["reference"]["agreements"][p]["spearman_rho"]["std"] for p in pairs]
    m_cos = [res["magic"]["reference"]["agreements"][p]["cosine_sim"]["mean"] for p in pairs]
    m_cos_s = [res["magic"]["reference"]["agreements"][p]["cosine_sim"]["std"] for p in pairs]
    u_rho = [res["musk"]["reference"]["agreements"][p]["spearman_rho"]["mean"] for p in pairs]
    u_rho_s = [res["musk"]["reference"]["agreements"][p]["spearman_rho"]["std"] for p in pairs]
    u_cos = [res["musk"]["reference"]["agreements"][p]["cosine_sim"]["mean"] for p in pairs]
    u_cos_s = [res["musk"]["reference"]["agreements"][p]["cosine_sim"]["std"] for p in pairs]

    kw = dict(capsize=2.0, error_kw={"lw": 0.8})
    b1 = ax2.bar(x - 1.5 * w, m_rho, yerr=m_rho_s, width=w, color="#2b8cbe", label="MAGIC: Spearman $\\rho$", **kw)
    b2 = ax2.bar(x - 0.5 * w, m_cos, yerr=m_cos_s, width=w, color="#74a9cf", hatch="//", edgecolor="white", label="MAGIC: Cosine Sim.", **kw)
    b3 = ax2.bar(x + 0.5 * w, u_rho, yerr=u_rho_s, width=w, color="#e34a33", label="Musk v2: Spearman $\\rho$", **kw)
    b4 = ax2.bar(x + 1.5 * w, u_cos, yerr=u_cos_s, width=w, color="#fdbb84", hatch="//", edgecolor="white", label="Musk v2: Cosine Sim.", **kw)

    for bars, stds in ((b1, m_rho_s), (b2, m_cos_s), (b3, u_rho_s), (b4, u_cos_s)):
        for bar, sd in zip(bars, stds):
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(pair_labels)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Agreement Score (5-fold mean $\\pm$ SD)")
    ax2.set_title("(b) Explanation Agreement: MAGIC vs. Musk v2", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3, ncol=2)

    out_pdf = REPORT_FIG_DIR / "fig2_explanations.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig2_explanations.pdf")
    plt.close(fig)


def make_fig3_failures(res: dict) -> None:
    """Pooled OOF margin-stratified disagreement & 5-fold complexity-vs-SHAP alignment."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), constrained_layout=True)

    ax = axes[0]
    bins = np.arange(1, 6)
    m_tree = [b["disagreement_rate"] * 100 for b in res["magic"]["reference"]["margin_failures_oof"]["tree"]]
    m_pce = [b["disagreement_rate"] * 100 for b in res["magic"]["reference"]["margin_failures_oof"]["pce"]]
    u_tree = [b["disagreement_rate"] * 100 for b in res["musk"]["reference"]["margin_failures_oof"]["tree"]]
    u_pce = [b["disagreement_rate"] * 100 for b in res["musk"]["reference"]["margin_failures_oof"]["pce"]]

    ax.plot(bins, m_tree, "-o", color=C_TREE, lw=1.4, ms=3.8, label="MAGIC: Tree ($d=5$)")
    ax.plot(bins, m_pce, "-s", color=C_PCE, lw=1.4, ms=3.8, label="MAGIC: PCE ($K=32$)")
    ax.plot(bins, u_tree, "--o", color=C_TREE, lw=1.2, ms=3.5, alpha=0.75, label="Musk v2: Tree ($d=6$)")
    ax.plot(bins, u_pce, "--s", color=C_PCE, lw=1.2, ms=3.5, alpha=0.75, label="Musk v2: PCE ($K=80$)")

    ax.set_xticks(bins)
    ax.set_xticklabels(["Q1\n(Boundary)", "Q2", "Q3", "Q4", "Q5\n(High Conf.)"])
    ax.set_xlabel("Teacher Confidence Quintile $|z_T(\\mathbf{x})|$ (Pooled OOF)")
    ax.set_ylabel("Student–Teacher Disagreement (%)")
    ax.set_title("(a) Disagreement Across Teacher Margin Quintiles", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    ax2 = axes[1]
    for ds, ls, lbl_prefix in [("magic", "-", "MAGIC"), ("musk", "--", "Musk v2")]:
        t_sw = res[ds]["tree_sweep"]
        p_sw = res[ds]["pce_sweep"]
        tx, _ = _arr(t_sw, "n_leaves")
        px, _ = _arr(p_sw, "n_terms")
        t_rho, t_rho_s = _arr(t_sw, "spearman_vs_shap")
        p_rho, p_rho_s = _arr(p_sw, "spearman_vs_shap")

        ax2.plot(tx, t_rho, f"{ls}o", color=C_TREE, lw=1.3, ms=3.2, alpha=1.0 if ds == "magic" else 0.78, label=f"{lbl_prefix}: Tree")
        ax2.fill_between(tx, t_rho - t_rho_s, t_rho + t_rho_s, color=C_TREE, alpha=0.10)
        ax2.plot(px, p_rho, f"{ls}s", color=C_PCE, lw=1.3, ms=3.2, alpha=1.0 if ds == "magic" else 0.78, label=f"{lbl_prefix}: PCE-HDMR")
        ax2.fill_between(px, p_rho - p_rho_s, p_rho + p_rho_s, color=C_PCE, alpha=0.10)

    ax2.set_xscale("log")
    ax2.set_ylim(0.1, 1.0)
    ax2.set_xlabel("Model Complexity (Leaves $L$ or Active Terms $K$, log scale)")
    ax2.set_ylabel("Spearman $\\rho$ vs. TreeSHAP (5-fold)")
    ax2.set_title("(b) Explanation Alignment Across Complexity", loc="left", fontweight="bold")
    ax2.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.4)

    out_pdf = REPORT_FIG_DIR / "fig3_failures.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig3_failures.pdf")
    plt.close(fig)


def main() -> None:
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    make_fig1_tradeoff(res)
    make_fig2_explanations(res)
    make_fig3_failures(res)
    print(f"Generated 3 5-fold CV figures in {REPORT_FIG_DIR}")


if __name__ == "__main__":
    main()
