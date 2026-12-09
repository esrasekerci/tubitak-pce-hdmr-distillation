"""Reproducible experiment pipeline for black-box distillation into interpretable students.

Runs on both benchmark datasets (MAGIC Gamma Telescope, d=10; Musk v2, d=166):
1. Trains and freezes a LightGBM teacher classifier on a stratified 70/15/15 split.
2. Distills the frozen teacher's log-odds z_T(x) into:
   - Student 1: Distilled Decision Tree (depth sweep).
   - Student 2: Distilled Sparse PCE-HDMR (sparsity K sweep, analytical Sobol' indices).
3. Computes exact TreeSHAP global feature importances on the frozen teacher.
4. Evaluates:
   (a) Fidelity to teacher (label agreement, logit R^2, probability MAE, KL divergence)
       and predictive retention (accuracy, AUROC vs. ground truth).
   (b) Interpretability-fidelity Pareto trade-offs across complexity sweeps.
   (c) Explanation agreement across (Tree, PCE-HDMR, TreeSHAP): Spearman rho,
       Kendall tau, Top-k Jaccard overlap, and cosine similarity.
   (d) Failure diagnostics: boundary-margin disagreement curves and PCE basis
       non-orthogonality under feature collinearity.

Saves structured JSON results to `results/experiment_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import shap
from scipy.special import expit
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from datasets import get_dataset
from students import DistilledDecisionTree, DistilledSparsePCEHDMR

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
SEED = 42


def kl_bernoulli(p_true: np.ndarray, p_approx: np.ndarray, eps: float = 1e-7) -> float:
    """Mean binary KL divergence D_KL(p_true || p_approx) in nats."""
    p = np.clip(p_true, eps, 1.0 - eps)
    q = np.clip(p_approx, eps, 1.0 - eps)
    kl = p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
    return float(np.mean(kl))


def evaluate_student(
    y_true: np.ndarray,
    z_teacher: np.ndarray,
    p_teacher: np.ndarray,
    y_teacher: np.ndarray,
    z_student: np.ndarray,
) -> Dict[str, float]:
    """Compute fidelity (vs. teacher) and predictive performance (vs. ground truth)."""
    p_student = expit(z_student)
    y_student = (z_student >= 0.0).astype(np.int64)
    return {
        "agreement": float(np.mean(y_student == y_teacher)),
        "logit_r2": float(r2_score(z_teacher, z_student)),
        "logit_rmse": float(np.sqrt(np.mean((z_teacher - z_student) ** 2))),
        "prob_mae": float(np.mean(np.abs(p_teacher - p_student))),
        "prob_kl": kl_bernoulli(p_teacher, p_student),
        "test_acc": float(accuracy_score(y_true, y_student)),
        "test_auc": float(roc_auc_score(y_true, p_student)),
        "test_f1": float(f1_score(y_true, y_student)),
    }


def explanation_agreement(
    imp_a: np.ndarray, imp_b: np.ndarray, top_ks: List[int]
) -> Dict[str, float]:
    """Compare two non-negative global feature importance vectors."""
    a = np.asarray(imp_a, dtype=np.float64)
    b = np.asarray(imp_b, dtype=np.float64)
    rho = float(spearmanr(a, b).statistic)
    tau = float(kendalltau(a, b).statistic)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 else 0.0

    out: Dict[str, float] = {
        "spearman_rho": 0.0 if np.isnan(rho) else rho,
        "kendall_tau": 0.0 if np.isnan(tau) else tau,
        "cosine_sim": cos,
    }
    rank_a = np.argsort(a)[::-1]
    rank_b = np.argsort(b)[::-1]
    for k in top_ks:
        set_a = set(rank_a[:k].tolist())
        set_b = set(rank_b[:k].tolist())
        jacc = len(set_a & set_b) / len(set_a | set_b)
        overlap = len(set_a & set_b) / k
        out[f"top{k}_jaccard"] = float(jacc)
        out[f"top{k}_overlap"] = float(overlap)
    return out


def margin_failure_profile(
    z_teacher: np.ndarray, y_teacher: np.ndarray, y_student: np.ndarray, n_bins: int = 5
) -> List[Dict[str, float]]:
    """Disagreement rate stratified by teacher confidence |z_T(x)| quantile bins."""
    abs_z = np.abs(z_teacher)
    quantiles = np.quantile(abs_z, np.linspace(0.0, 1.0, n_bins + 1))
    disagree = (y_student != y_teacher).astype(np.float64)
    bins_out: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = quantiles[i], quantiles[i + 1]
        if i == n_bins - 1:
            mask = (abs_z >= lo) & (abs_z <= hi)
        else:
            mask = (abs_z >= lo) & (abs_z < hi)
        bins_out.append(
            {
                "bin": i + 1,
                "z_low": float(lo),
                "z_high": float(hi),
                "z_mean": float(abs_z[mask].mean()) if mask.any() else 0.0,
                "n_samples": int(mask.sum()),
                "disagreement_rate": float(disagree[mask].mean()) if mask.any() else 0.0,
            }
        )
    return bins_out


def pce_orthogonality_diagnostic(
    pce: DistilledSparsePCEHDMR, X_eval: np.ndarray
) -> Dict[str, float]:
    """Quantify departure from orthogonality of the active PCE basis under real inputs."""
    u = pce._transform_to_uniform(X_eval, fit=False)
    active_terms = [pce.candidate_terms_[idx] for idx in pce.active_indices_]
    Psi = pce._eval_design_matrix(u, active_terms)
    Psi_c = Psi - Psi.mean(axis=0, keepdims=True)
    G = (Psi_c.T @ Psi_c) / Psi_c.shape[0]
    k = G.shape[0]
    off_diag = G - np.diag(np.diag(G))
    off_rms = float(np.sqrt(np.sum(off_diag ** 2) / max(1, k * (k - 1))))
    max_off = float(np.max(np.abs(off_diag))) if k > 1 else 0.0
    var_analytical = float(np.sum(pce.coefs_ ** 2))
    var_empirical = float(np.var(pce.predict_logits(X_eval)))
    return {
        "off_diag_rms": off_rms,
        "max_off_diag": max_off,
        "var_analytical": var_analytical,
        "var_empirical": var_empirical,
        "var_ratio_emp_to_ana": var_empirical / max(var_analytical, 1e-12),
    }


def run_dataset_experiment(ds_name: str) -> Dict[str, Any]:
    """Run full teacher training, distillation sweeps, TreeSHAP, and diagnostics."""
    print(f"\n=== Running experiment on {ds_name.upper()} ===")
    X, y, feature_names = get_dataset(ds_name)
    n_samples, n_features = X.shape

    # Stratified 70 / 15 / 15 split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    # Dataset correlation summary
    corr = np.corrcoef(X_train, rowvar=False)
    off_corr = np.abs(corr[np.triu_indices_from(corr, k=1)])

    # 1. Train & freeze black-box teacher (LightGBM)
    teacher = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    teacher.fit(X_train, y_train)

    z_train = teacher.predict(X_train, raw_score=True)
    z_val = teacher.predict(X_val, raw_score=True)
    z_test = teacher.predict(X_test, raw_score=True)
    p_test = expit(z_test)
    y_pred_teacher_test = (z_test >= 0.0).astype(np.int64)

    teacher_metrics = {
        "test_acc": float(accuracy_score(y_test, y_pred_teacher_test)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "test_f1": float(f1_score(y_test, y_pred_teacher_test)),
        "logit_std": float(np.std(z_test)),
    }
    print(
        f"  Teacher (LightGBM): Acc={teacher_metrics['test_acc']:.4f}, "
        f"AUC={teacher_metrics['test_auc']:.4f}, F1={teacher_metrics['test_f1']:.4f}"
    )

    # 2. Exact TreeSHAP on frozen teacher (log-odds space)
    explainer = shap.TreeExplainer(teacher)
    shap_vals = explainer.shap_values(X_test)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]
    shap_raw = np.mean(np.abs(shap_vals), axis=0)
    shap_imp = shap_raw / np.sum(shap_raw)

    # Dataset-specific sweep configurations
    if ds_name == "magic":
        tree_depths = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
        pce_ks = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
        pce_cfg = dict(max_degree_main=5, max_degree_inter=4, max_inter_features=10)
        ref_depth = 5
        ref_k = 32
        top_ks = [3, 5]
    else:
        tree_depths = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
        pce_ks = [5, 10, 20, 40, 60, 80, 120, 160, 220, 300, 400]
        pce_cfg = dict(max_degree_main=3, max_degree_inter=2, max_inter_features=40)
        ref_depth = 6
        ref_k = 80
        top_ks = [5, 10, 20]

    # 3. Student 1: Distilled Decision Tree sweep
    tree_sweep: List[Dict[str, Any]] = []
    ref_tree_model: DistilledDecisionTree | None = None
    for d in tree_depths:
        dt = DistilledDecisionTree(max_depth=d, min_samples_leaf=10, random_state=SEED)
        dt.fit(X_train, z_train)
        z_s_test = dt.predict_logits(X_test)
        z_s_val = dt.predict_logits(X_val)
        m_test = evaluate_student(y_test, z_test, p_test, y_pred_teacher_test, z_s_test)
        m_val_r2 = float(r2_score(z_val, z_s_val))
        imp = dt.feature_importance()
        agr_shap = explanation_agreement(imp, shap_imp, top_ks)
        entry = {
            "max_depth": d,
            "actual_depth": dt.actual_depth,
            "n_leaves": dt.n_leaves,
            "val_logit_r2": m_val_r2,
            **m_test,
            "spearman_vs_shap": agr_shap["spearman_rho"],
            "kendall_vs_shap": agr_shap["kendall_tau"],
            "cosine_vs_shap": agr_shap["cosine_sim"],
            f"top{top_ks[0]}_jaccard_vs_shap": agr_shap[f"top{top_ks[0]}_jaccard"],
        }
        tree_sweep.append(entry)
        if d == ref_depth:
            ref_tree_model = dt
        print(
            f"  [Tree d={d:2d}, L={dt.n_leaves:3d}] Agr={m_test['agreement']:.4f}, "
            f"R2={m_test['logit_r2']:.4f}, Acc={m_test['test_acc']:.4f}, "
            f"rho(SHAP)={agr_shap['spearman_rho']:.3f}"
        )

    # 4. Student 2: Distilled Sparse PCE-HDMR sweep
    pce = DistilledSparsePCEHDMR(**pce_cfg, n_terms=ref_k, random_state=SEED)
    pce.fit_basis_and_path(X_train, z_train, max_path_terms=max(pce_ks) + 10)
    print(f"  PCE-HDMR candidate basis size: {len(pce.candidate_terms_)} terms")

    pce_sweep: List[Dict[str, Any]] = []
    ref_pce_snapshot: Dict[str, Any] = {}
    for k in pce_ks:
        pce.refit_for_k(k)
        z_s_test = pce.predict_logits(X_test)
        z_s_val = pce.predict_logits(X_val)
        m_test = evaluate_student(y_test, z_test, p_test, y_pred_teacher_test, z_s_test)
        m_val_r2 = float(r2_score(z_val, z_s_val))
        sobol = pce.analytical_sobol_indices()
        imp = sobol["ST_norm"]
        agr_shap = explanation_agreement(imp, shap_imp, top_ks)
        bsum = pce.basis_summary()
        entry = {
            "n_terms": pce.complexity,
            "val_logit_r2": m_val_r2,
            **m_test,
            **bsum,
            "interaction_share": float(sobol["interaction_share"][0]),
            "spearman_vs_shap": agr_shap["spearman_rho"],
            "kendall_vs_shap": agr_shap["kendall_tau"],
            "cosine_vs_shap": agr_shap["cosine_sim"],
            f"top{top_ks[0]}_jaccard_vs_shap": agr_shap[f"top{top_ks[0]}_jaccard"],
        }
        pce_sweep.append(entry)
        if k == ref_k:
            ref_pce_snapshot = {
                "n_terms": pce.complexity,
                "metrics": m_test,
                "sobol_S1": sobol["S1"].tolist(),
                "sobol_ST": sobol["ST"].tolist(),
                "sobol_ST_norm": sobol["ST_norm"].tolist(),
                "interaction_share": float(sobol["interaction_share"][0]),
                "basis_summary": bsum,
                "orthogonality": pce_orthogonality_diagnostic(pce, X_test),
                "margin_failures": margin_failure_profile(
                    z_test, y_pred_teacher_test, (z_s_test >= 0.0).astype(np.int64)
                ),
            }
        print(
            f"  [PCE  K={pce.complexity:3d}] Agr={m_test['agreement']:.4f}, "
            f"R2={m_test['logit_r2']:.4f}, Acc={m_test['test_acc']:.4f}, "
            f"Inter={sobol['interaction_share'][0]:.2f}, rho(SHAP)={agr_shap['spearman_rho']:.3f}"
        )

    assert ref_tree_model is not None
    ref_tree_imp = ref_tree_model.feature_importance()
    ref_pce_imp = np.asarray(ref_pce_snapshot["sobol_ST_norm"], dtype=np.float64)
    ref_tree_pred = ref_tree_model.predict(X_test)

    # 5. Pairwise explanation agreement at reference operating points
    agreements = {
        "tree_vs_pce": explanation_agreement(ref_tree_imp, ref_pce_imp, top_ks),
        "tree_vs_shap": explanation_agreement(ref_tree_imp, shap_imp, top_ks),
        "pce_vs_shap": explanation_agreement(ref_pce_imp, shap_imp, top_ks),
    }
    print("  Explanation agreement at reference operating points:")
    for pair, vals in agreements.items():
        print(
            f"    {pair:14s}: rho={vals['spearman_rho']:.3f}, "
            f"tau={vals['kendall_tau']:.3f}, cos={vals['cosine_sim']:.3f}, "
            f"top{top_ks[0]}_J={vals[f'top{top_ks[0]}_jaccard']:.3f}"
        )

    return {
        "dataset": {
            "name": ds_name,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_train": int(X_train.shape[0]),
            "n_val": int(X_val.shape[0]),
            "n_test": int(X_test.shape[0]),
            "pos_rate": float(y.mean()),
            "median_abs_corr": float(np.median(off_corr)),
            "max_abs_corr": float(np.max(off_corr)),
            "frac_high_corr_07": float((off_corr > 0.7).mean()),
            "feature_names": feature_names,
        },
        "teacher": teacher_metrics,
        "top_ks": top_ks,
        "ref_config": {"tree_max_depth": ref_depth, "pce_n_terms": ref_k},
        "tree_sweep": tree_sweep,
        "pce_sweep": pce_sweep,
        "reference": {
            "tree": {
                "max_depth": ref_depth,
                "actual_depth": ref_tree_model.actual_depth,
                "n_leaves": ref_tree_model.n_leaves,
                "metrics": evaluate_student(
                    y_test,
                    z_test,
                    p_test,
                    y_pred_teacher_test,
                    ref_tree_model.predict_logits(X_test),
                ),
                "importance": ref_tree_imp.tolist(),
                "margin_failures": margin_failure_profile(
                    z_test, y_pred_teacher_test, ref_tree_pred
                ),
            },
            "pce": ref_pce_snapshot,
            "shap": {
                "importance": shap_imp.tolist(),
                "raw_mean_abs": shap_raw.tolist(),
            },
            "agreements": agreements,
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Any] = {}
    for ds_name in ("magic", "musk"):
        all_results[ds_name] = run_dataset_experiment(ds_name)

    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
