"""Generate IEEE Q1 vector PDF figures with 5-fold CV uncertainty bands.

Produces three publication-grade figures in `report/figures/` (and copies in `results/`):
  - fig1_tradeoff.pdf      : 5-fold mean +/- 1 SD Pareto curves (EBM GA^2M vs. PCE-HDMR).
  - fig2_explanations.pdf  : Top named features on Credit Default & cross-dataset agreement.
  - fig3_failures.pdf      : OOF margin-stratified disagreement & complexity-vs-SHAP rho.
"""

from __future__ import annotations

import json
import shutil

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
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

C_EBM = "#1f77b4"    # Steel Blue (GA^2M / EBM)
C_PCE = "#d95f02"    # Vermilion (Sparse PCE-HDMR)
C_SHAP = "#1b9e77"   # Teal (TreeSHAP)
C_TEACH = "#333333"  # Charcoal (Frozen LightGBM)


def _arr(sweep: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    mean = np.array([row[key]["mean"] for row in sweep], dtype=np.float64)
    std = np.array([row[key]["std"] for row in sweep], dtype=np.float64)
    return mean, std


def make_fig1_tradeoff(res: dict) -> None:
    """2x2 5-fold CV Pareto curves on Credit Default (d=23) and UCI HAR (d=561)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.35), constrained_layout=True)
    datasets = [
        ("credit_default", "Credit Default ($d=23$, 5-fold Stratified CV)"),
        ("har", "UCI HAR Smartphones ($d=561$, 5-fold Subject-Disjoint CV)"),
    ]

    for row, (ds, title) in enumerate(datasets):
        r = res[ds]
        e_sw = r["ebm_sweep"]
        p_sw = r["pce_sweep"]
        ref_ek = r["ref_config"]["ebm_k"]
        ref_pk = r["ref_config"]["pce_k"]

        ex, _ = _arr(e_sw, "n_terms")
        px, _ = _arr(p_sw, "n_terms")

        e_agr, e_agr_s = _arr(e_sw, "agreement")
        p_agr, p_agr_s = _arr(p_sw, "agreement")
        e_acc, _ = _arr(e_sw, "test_acc")
        p_acc, _ = _arr(p_sw, "test_acc")

        ax = axes[row, 0]
        ax.plot(ex, e_agr, "-o", color=C_EBM, ms=3.2, lw=1.4, label="EBM ($\\mathrm{GA}^2\\mathrm{M}$): Teacher Agr.")
        ax.fill_between(ex, e_agr - e_agr_s, e_agr + e_agr_s, color=C_EBM, alpha=0.14)
        ax.plot(px, p_agr, "-s", color=C_PCE, ms=3.2, lw=1.4, label="PCE-HDMR: Teacher Agr.")
        ax.fill_between(px, p_agr - p_agr_s, p_agr + p_agr_s, color=C_PCE, alpha=0.14)

        ax.plot(ex, e_acc, "--o", color=C_EBM, ms=2.6, lw=1.0, alpha=0.75, label="EBM: Test Acc.")
        ax.plot(px, p_acc, "--s", color=C_PCE, ms=2.6, lw=1.0, alpha=0.75, label="PCE-HDMR: Test Acc.")

        t_mean = r["teacher"]["test_acc"]["mean"]
        ax.axhline(t_mean, color=C_TEACH, ls=":", lw=1.2, label=f"Teacher Acc. ({t_mean:.3f})")

        ref_e = next(x for x in e_sw if int(round(x["n_terms"]["mean"])) == ref_ek)
        ref_p = next(x for x in p_sw if int(round(x["n_terms"]["mean"])) == ref_pk)
        ax.scatter([ref_e["n_terms"]["mean"]], [ref_e["agreement"]["mean"]], marker="*", s=80, color=C_EBM, edgecolor="k", zorder=5)
        ax.scatter([ref_p["n_terms"]["mean"]], [ref_p["agreement"]["mean"]], marker="*", s=80, color=C_PCE, edgecolor="k", zorder=5)

        ax.set_xscale("log")
        ax.set_ylabel("Agreement / Accuracy")
        ax.set_title(f"({chr(97 + 2*row)}) {title}", loc="left", fontweight="bold")
        if row == 1:
            ax.set_xlabel("Active Functional Terms $K$ (log scale)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)

        ax2 = axes[row, 1]
        e_r2, e_r2_s = _arr(e_sw, "logit_r2")
        p_r2, p_r2_s = _arr(p_sw, "logit_r2")
        p_q2, _ = _arr(p_sw, "loo_q2")

        ax2.plot(ex, e_r2, "-o", color=C_EBM, ms=3.2, lw=1.4, label="EBM ($\\mathrm{GA}^2\\mathrm{M}$) Test $R^2_{\\mathrm{logit}}$")
        ax2.fill_between(ex, e_r2 - e_r2_s, e_r2 + e_r2_s, color=C_EBM, alpha=0.14)
        ax2.plot(px, p_r2, "-s", color=C_PCE, ms=3.2, lw=1.4, label="PCE-HDMR Test $R^2_{\\mathrm{logit}}$")
        ax2.fill_between(px, p_r2 - p_r2_s, p_r2 + p_r2_s, color=C_PCE, alpha=0.14)
        ax2.plot(px, p_q2, ":^", color="#8c2d04", ms=2.6, lw=1.0, alpha=0.82, label="PCE-HDMR Analytical $Q^2_{\\mathrm{LOO}}$")

        ax2.scatter([ref_e["n_terms"]["mean"]], [ref_e["logit_r2"]["mean"]], marker="*", s=80, color=C_EBM, edgecolor="k", zorder=5)
        ax2.scatter([ref_p["n_terms"]["mean"]], [ref_p["logit_r2"]["mean"]], marker="*", s=80, color=C_PCE, edgecolor="k", zorder=5)

        ax2.set_xscale("log")
        ax2.set_ylabel("Log-Odds Fidelity ($R^2_{\\mathrm{logit}}$)")
        ax2.set_title(f"({chr(97 + 2*row + 1)}) Logit Fidelity and Analytical $Q^2_{{\\mathrm{{LOO}}}}$", loc="left", fontweight="bold")
        if row == 1:
            ax2.set_xlabel("Active Functional Terms $K$ (log scale)")
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)

    out_pdf = REPORT_FIG_DIR / "fig1_tradeoff.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig1_tradeoff.pdf")
    plt.close(fig)


def make_fig2_explanations(res: dict) -> None:
    """Top-10 named Credit Default attributions (5-fold +/- SD) & cross-dataset agreement."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), constrained_layout=True)

    # Left: Credit Default top-10 features by TreeSHAP
    ax = axes[0]
    r_c = res["credit_default"]
    feats = r_c["dataset"]["feature_names"]
    imp = r_c["reference"]["importance_mean"]
    imp_e, std_e = np.array(imp["ebm"]), np.array(imp["ebm_std"])
    imp_p, std_p = np.array(imp["pce"]), np.array(imp["pce_std"])
    imp_s, std_s = np.array(imp["shap"]), np.array(imp["shap_std"])

    top10 = np.argsort(imp_s)[-10:]  # ascending order of top 10
    y = np.arange(len(top10))
    h = 0.26

    ax.barh(y + h, imp_s[top10], xerr=std_s[top10], height=h, color=C_SHAP, capsize=1.5, error_kw={"lw": 0.7}, label="Teacher TreeSHAP")
    ax.barh(y, imp_p[top10], xerr=std_p[top10], height=h, color=C_PCE, capsize=1.5, error_kw={"lw": 0.7}, label="PCE-HDMR ($\\tilde{S}_{T_j}$)")
    ax.barh(y - h, imp_e[top10], xerr=std_e[top10], height=h, color=C_EBM, capsize=1.5, error_kw={"lw": 0.7}, label="EBM ($\\mathrm{GA}^2\\mathrm{M}$)")

    ax.set_yticks(y)
    ax.set_yticklabels([feats[i] for i in top10])
    ax.set_xlabel("Normalized Global Importance (5-fold mean $\\pm$ SD)")
    ax.set_title("(a) Credit Default ($d=23$): Top-10 Features", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Right: Pairwise agreement Credit Default vs. UCI HAR
    ax2 = axes[1]
    pairs = ["ebm_vs_pce", "ebm_vs_shap", "pce_vs_shap"]
    pair_labels = ["EBM vs.\nPCE-HDMR", "EBM vs.\nTreeSHAP", "PCE-HDMR vs.\nTreeSHAP"]
    x = np.arange(len(pairs))
    w = 0.18

    c_rho = [res["credit_default"]["reference"]["agreements"][p]["spearman_rho"]["mean"] for p in pairs]
    c_rho_s = [res["credit_default"]["reference"]["agreements"][p]["spearman_rho"]["std"] for p in pairs]
    c_cos = [res["credit_default"]["reference"]["agreements"][p]["cosine_sim"]["mean"] for p in pairs]
    c_cos_s = [res["credit_default"]["reference"]["agreements"][p]["cosine_sim"]["std"] for p in pairs]
    h_rho = [res["har"]["reference"]["agreements"][p]["spearman_rho"]["mean"] for p in pairs]
    h_rho_s = [res["har"]["reference"]["agreements"][p]["spearman_rho"]["std"] for p in pairs]
    h_cos = [res["har"]["reference"]["agreements"][p]["cosine_sim"]["mean"] for p in pairs]
    h_cos_s = [res["har"]["reference"]["agreements"][p]["cosine_sim"]["std"] for p in pairs]

    kw = dict(capsize=2.0, error_kw={"lw": 0.8})
    b1 = ax2.bar(x - 1.5 * w, c_rho, yerr=c_rho_s, width=w, color="#2b8cbe", label="Credit: Spearman $\\rho$", **kw)
    b2 = ax2.bar(x - 0.5 * w, c_cos, yerr=c_cos_s, width=w, color="#74a9cf", hatch="//", edgecolor="white", label="Credit: Cosine Sim.", **kw)
    b3 = ax2.bar(x + 0.5 * w, h_rho, yerr=h_rho_s, width=w, color="#e34a33", label="HAR: Spearman $\\rho$", **kw)
    b4 = ax2.bar(x + 1.5 * w, h_cos, yerr=h_cos_s, width=w, color="#fdbb84", hatch="//", edgecolor="white", label="HAR: Cosine Sim.", **kw)

    for bars, stds in ((b1, c_rho_s), (b2, c_cos_s), (b3, h_rho_s), (b4, h_cos_s)):
        for bar, sd in zip(bars, stds):
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(pair_labels)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Agreement Score (5-fold mean $\\pm$ SD)")
    ax2.set_title("(b) Explanation Agreement: Credit vs. UCI HAR", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.1, ncol=2)

    out_pdf = REPORT_FIG_DIR / "fig2_explanations.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, RESULTS_DIR / "fig2_explanations.pdf")
    plt.close(fig)


def make_fig3_failures(res: dict) -> None:
    """Pooled OOF margin-stratified disagreement & 5-fold complexity-vs-SHAP alignment."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), constrained_layout=True)

    ax = axes[0]
    bins = np.arange(1, 6)
    c_ebm = [b["disagreement_rate"] * 100 for b in res["credit_default"]["reference"]["margin_failures_oof"]["ebm"]]
    c_pce = [b["disagreement_rate"] * 100 for b in res["credit_default"]["reference"]["margin_failures_oof"]["pce"]]
    h_ebm = [b["disagreement_rate"] * 100 for b in res["har"]["reference"]["margin_failures_oof"]["ebm"]]
    h_pce = [b["disagreement_rate"] * 100 for b in res["har"]["reference"]["margin_failures_oof"]["pce"]]

    ax.plot(bins, c_ebm, "-o", color=C_EBM, lw=1.4, ms=3.8, label="Credit: EBM ($K=32$)")
    ax.plot(bins, c_pce, "-s", color=C_PCE, lw=1.4, ms=3.8, label="Credit: PCE ($K=32$)")
    ax.plot(bins, h_ebm, "--o", color=C_EBM, lw=1.2, ms=3.5, alpha=0.78, label="HAR: EBM ($K=80$)")
    ax.plot(bins, h_pce, "--s", color=C_PCE, lw=1.2, ms=3.5, alpha=0.78, label="HAR: PCE ($K=80$)")

    ax.set_xticks(bins)
    ax.set_xticklabels(["Q1\n(Boundary)", "Q2", "Q3", "Q4", "Q5\n(High Conf.)"])
    ax.set_xlabel("Teacher Margin Quintile (Pooled OOF)")
    ax.set_ylabel("Student–Teacher Disagreement (%)")
    ax.set_title("(a) Disagreement Across Teacher Margin Quintiles", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    ax2 = axes[1]
    for ds, ls, lbl_prefix in [("credit_default", "-", "Credit"), ("har", "--", "HAR")]:
        e_sw = res[ds]["ebm_sweep"]
        p_sw = res[ds]["pce_sweep"]
        ex, _ = _arr(e_sw, "n_terms")
        px, _ = _arr(p_sw, "n_terms")
        e_rho, e_rho_s = _arr(e_sw, "spearman_vs_shap")
        p_rho, p_rho_s = _arr(p_sw, "spearman_vs_shap")

        ax2.plot(ex, e_rho, f"{ls}o", color=C_EBM, lw=1.3, ms=3.2, alpha=1.0 if ds == "credit_default" else 0.78, label=f"{lbl_prefix}: EBM")
        ax2.fill_between(ex, e_rho - e_rho_s, e_rho + e_rho_s, color=C_EBM, alpha=0.10)
        ax2.plot(px, p_rho, f"{ls}s", color=C_PCE, lw=1.3, ms=3.2, alpha=1.0 if ds == "credit_default" else 0.78, label=f"{lbl_prefix}: PCE-HDMR")
        ax2.fill_between(px, p_rho - p_rho_s, p_rho + p_rho_s, color=C_PCE, alpha=0.10)

    ax2.set_xscale("log")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Active Functional Terms $K$ (log scale)")
    ax2.set_ylabel("Spearman $\\rho$ vs. TreeSHAP (5-fold)")
    ax2.set_title("(b) Explanation Alignment Across Complexity", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3)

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
    print(f"Generated 3 IEEE Q1 figures in {REPORT_FIG_DIR}")


if __name__ == "__main__":
    main()
