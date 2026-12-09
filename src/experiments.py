"""5-fold stratified cross-validation pipeline with statistical hypothesis testing.

For each benchmark dataset (MAGIC Gamma Telescope, d=10; Musk v2, d=166):
  1. Runs 5-fold stratified CV (random_state=42).
  2. Trains and freezes a LightGBM teacher using inner-validation early stopping.
  3. Distills the frozen teacher's log-odds z_T(x) into:
     - Student 1: Distilled Decision Tree (CART logit distillation, depth sweep).
     - Student 2: Distilled Sparse PCE-HDMR (LARS-OLS with analytical LOO Q^2 and
       closed-form Sobol' sensitivity indices, sparsity K sweep).
  4. Trains direct-supervised (non-distilled) student controls at reference complexity
     to test whether distillation improves predictive performance over hard labels.
  5. Computes exact TreeSHAP global attributions on the frozen teacher per fold.
  6. Aggregates mean +/- std across folds, runs paired t-tests, Wilcoxon signed-rank
     tests, and exact McNemar tests on pooled out-of-fold predictions, and records
     wall-clock runtime and PCE orthogonality diagnostics.

Outputs structured JSON to `results/experiment_results.json`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import shap
from scipy.special import expit
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from config import DEFAULT_CONFIG, DatasetExperimentConfig, RESULTS_DIR
from datasets import get_dataset
from metrics import (
    aggregate_dicts,
    evaluate_predictions,
    expected_calibration_error,
    explanation_agreement,
    margin_failure_profile,
    mcnemar_exact_test,
    paired_fold_test,
)
from students import DistilledDecisionTree, DistilledSparsePCEHDMR


def _train_frozen_teacher(
    X_train: np.ndarray, y_train: np.ndarray, seed: int
) -> tuple[lgb.LGBMClassifier, float, int]:
    """Train LightGBM teacher with inner-validation early stopping, then freeze."""
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train,
        y_train,
        test_size=DEFAULT_CONFIG.inner_val_fraction,
        stratify=y_train,
        random_state=seed,
    )
    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(**DEFAULT_CONFIG.teacher_params, random_state=seed)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_es, y_es)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    elapsed = time.perf_counter() - t0
    best_iter = int(model.best_iteration_ or DEFAULT_CONFIG.teacher_params["n_estimators"])
    return model, elapsed, best_iter


def _extract_shap_importance(
    teacher: lgb.LGBMClassifier, X_test: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute normalized mean |TreeSHAP| global feature importances in log-odds space."""
    t0 = time.perf_counter()
    explainer = shap.TreeExplainer(teacher)
    vals = explainer.shap_values(X_test)
    if isinstance(vals, list):
        vals = vals[1]
    elif vals.ndim == 3:
        vals = vals[:, :, 1]
    raw = np.mean(np.abs(vals), axis=0)
    elapsed = time.perf_counter() - t0
    return raw / np.sum(raw), elapsed


def run_dataset_cv(ds_cfg: DatasetExperimentConfig) -> Dict[str, Any]:
    """Execute 5-fold stratified CV for one dataset."""
    print(f"\n=== 5-Fold Stratified CV on {ds_cfg.name.upper()} ===")
    X, y, feature_names = get_dataset(ds_cfg.name)
    n_samples, n_features = X.shape

    corr = np.corrcoef(X, rowvar=False)
    off_corr = np.abs(corr[np.triu_indices_from(corr, k=1)])

    skf = StratifiedKFold(
        n_splits=DEFAULT_CONFIG.n_folds, shuffle=True, random_state=DEFAULT_CONFIG.seed
    )

    teacher_folds: List[Dict[str, float]] = []
    tree_sweep_folds: Dict[int, List[Dict[str, float]]] = {d: [] for d in ds_cfg.tree_depths}
    pce_sweep_folds: Dict[int, List[Dict[str, float]]] = {k: [] for k in ds_cfg.pce_ks}

    ref_tree_folds: List[Dict[str, float]] = []
    ref_pce_folds: List[Dict[str, float]] = []
    direct_tree_folds: List[Dict[str, float]] = []
    direct_pce_folds: List[Dict[str, float]] = []
    ortho_folds: List[Dict[str, float]] = []
    agree_folds: Dict[str, List[Dict[str, float]]] = {
        "tree_vs_pce": [],
        "tree_vs_shap": [],
        "pce_vs_shap": [],
    }
    timing_folds: List[Dict[str, float]] = []

    imp_tree_folds: List[np.ndarray] = []
    imp_pce_folds: List[np.ndarray] = []
    imp_shap_folds: List[np.ndarray] = []
    pce_s1_folds: List[np.ndarray] = []
    pce_st_folds: List[np.ndarray] = []

    # Out-of-fold pooled arrays for exact McNemar & margin-stratified diagnostics
    oof_y_true = np.empty(n_samples, dtype=np.int64)
    oof_z_teacher = np.empty(n_samples, dtype=np.float64)
    oof_y_teacher = np.empty(n_samples, dtype=np.int64)
    oof_y_tree = np.empty(n_samples, dtype=np.int64)
    oof_y_pce = np.empty(n_samples, dtype=np.int64)
    oof_y_direct_tree = np.empty(n_samples, dtype=np.int64)

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        fold_seed = DEFAULT_CONFIG.seed + fold_idx
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # 1. Frozen Teacher
        teacher, t_teacher, best_iter = _train_frozen_teacher(X_tr, y_tr, seed=fold_seed)
        z_tr = teacher.predict(X_tr, raw_score=True)
        z_te = teacher.predict(X_te, raw_score=True)
        p_te = expit(z_te)
        y_pred_t = (z_te >= 0.0).astype(np.int64)

        teacher_folds.append(
            {
                "test_acc": float(accuracy_score(y_te, y_pred_t)),
                "test_auc": float(roc_auc_score(y_te, p_te)),
                "test_f1": float(f1_score(y_te, y_pred_t)),
                "brier": float(brier_score_loss(y_te, p_te)),
                "ece": expected_calibration_error(y_te, p_te),
                "best_iter": float(best_iter),
                "fit_sec": float(t_teacher),
            }
        )

        # 2. Exact TreeSHAP on frozen teacher
        shap_imp, t_shap = _extract_shap_importance(teacher, X_te)
        imp_shap_folds.append(shap_imp)

        # 3. Direct-trained (non-distilled) baselines at reference complexity
        direct_dt = DecisionTreeClassifier(
            max_depth=ds_cfg.ref_tree_depth,
            min_samples_leaf=DEFAULT_CONFIG.tree_min_samples_leaf,
            random_state=fold_seed,
        )
        direct_dt.fit(X_tr, y_tr)
        p_dir_dt = np.clip(direct_dt.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
        z_dir_dt = np.log(p_dir_dt / (1.0 - p_dir_dt))
        direct_tree_folds.append(evaluate_predictions(y_te, z_te, p_te, y_pred_t, z_dir_dt))
        oof_y_direct_tree[te_idx] = direct_dt.predict(X_te)

        # Direct PCE on smooth Laplace-smoothed hard log-odds targets (y in {0,1} -> +/- 3.0)
        y_tr_logit = np.where(y_tr == 1, 3.0, -3.0)
        direct_pce = DistilledSparsePCEHDMR(
            max_degree_main=ds_cfg.pce_max_degree_main,
            max_degree_inter=ds_cfg.pce_max_degree_inter,
            max_inter_features=ds_cfg.pce_max_inter_features,
            n_terms=ds_cfg.ref_pce_k,
            ridge_eps=DEFAULT_CONFIG.pce_ridge_eps,
            random_state=fold_seed,
        )
        direct_pce.fit_basis_and_path(X_tr, y_tr_logit, max_path_terms=ds_cfg.ref_pce_k + 5)
        direct_pce.refit_for_k(ds_cfg.ref_pce_k)
        direct_pce_folds.append(
            evaluate_predictions(y_te, z_te, p_te, y_pred_t, direct_pce.predict_logits(X_te))
        )

        # 4. Student 1: Distilled Decision Tree sweep
        ref_tree_imp = np.zeros(n_features, dtype=np.float64)
        t_tree_fit = 0.0
        for d in ds_cfg.tree_depths:
            t0 = time.perf_counter()
            dt = DistilledDecisionTree(
                max_depth=d,
                min_samples_leaf=DEFAULT_CONFIG.tree_min_samples_leaf,
                random_state=fold_seed,
            )
            dt.fit(X_tr, z_tr)
            dt_sec = time.perf_counter() - t0
            z_s = dt.predict_logits(X_te)
            m = evaluate_predictions(y_te, z_te, p_te, y_pred_t, z_s)
            imp = dt.feature_importance()
            agr = explanation_agreement(imp, shap_imp, ds_cfg.top_ks)
            row = {
                "max_depth": float(d),
                "actual_depth": float(dt.actual_depth),
                "n_leaves": float(dt.n_leaves),
                **m,
                "spearman_vs_shap": agr["spearman_rho"],
                "kendall_vs_shap": agr["kendall_tau"],
                "cosine_vs_shap": agr["cosine_sim"],
            }
            tree_sweep_folds[d].append(row)
            if d == ds_cfg.ref_tree_depth:
                t_tree_fit = dt_sec
                ref_tree_folds.append(row)
                ref_tree_imp = imp
                oof_y_tree[te_idx] = (z_s >= 0.0).astype(np.int64)

        # 5. Student 2: Distilled Sparse PCE-HDMR sweep
        t0 = time.perf_counter()
        pce = DistilledSparsePCEHDMR(
            max_degree_main=ds_cfg.pce_max_degree_main,
            max_degree_inter=ds_cfg.pce_max_degree_inter,
            max_inter_features=ds_cfg.pce_max_inter_features,
            n_terms=ds_cfg.ref_pce_k,
            ridge_eps=DEFAULT_CONFIG.pce_ridge_eps,
            random_state=fold_seed,
        )
        pce.fit_basis_and_path(X_tr, z_tr, max_path_terms=max(ds_cfg.pce_ks) + 10)
        t_pce_path = time.perf_counter() - t0

        ref_pce_imp = np.zeros(n_features, dtype=np.float64)
        t_pce_sobol = 0.0
        for k in ds_cfg.pce_ks:
            pce.refit_for_k(k)
            z_s = pce.predict_logits(X_te)
            m = evaluate_predictions(y_te, z_te, p_te, y_pred_t, z_s)
            t_s0 = time.perf_counter()
            sobol = pce.analytical_sobol_indices()
            sobol_sec = time.perf_counter() - t_s0
            imp = sobol["ST_norm"]
            agr = explanation_agreement(imp, shap_imp, ds_cfg.top_ks)
            bsum = pce.basis_summary()
            row = {
                "n_terms": float(pce.complexity),
                "loo_q2": float(pce.loo_q2_),
                **m,
                "n_main_terms": float(bsum["n_main_terms"]),
                "n_inter_terms": float(bsum["n_inter_terms"]),
                "n_unique_features": float(bsum["n_unique_features"]),
                "interaction_share": float(sobol["interaction_share"][0]),
                "spearman_vs_shap": agr["spearman_rho"],
                "kendall_vs_shap": agr["kendall_tau"],
                "cosine_vs_shap": agr["cosine_sim"],
            }
            pce_sweep_folds[k].append(row)
            if k == ds_cfg.ref_pce_k:
                t_pce_sobol = sobol_sec
                ref_pce_folds.append(row)
                ref_pce_imp = imp
                pce_s1_folds.append(sobol["S1"])
                pce_st_folds.append(sobol["ST"])
                ortho_folds.append(pce.orthogonality_diagnostic(X_te))
                oof_y_pce[te_idx] = (z_s >= 0.0).astype(np.int64)

        imp_tree_folds.append(ref_tree_imp)
        imp_pce_folds.append(ref_pce_imp)

        agree_folds["tree_vs_pce"].append(
            explanation_agreement(ref_tree_imp, ref_pce_imp, ds_cfg.top_ks)
        )
        agree_folds["tree_vs_shap"].append(
            explanation_agreement(ref_tree_imp, shap_imp, ds_cfg.top_ks)
        )
        agree_folds["pce_vs_shap"].append(
            explanation_agreement(ref_pce_imp, shap_imp, ds_cfg.top_ks)
        )
        timing_folds.append(
            {
                "teacher_fit_sec": t_teacher,
                "tree_ref_fit_sec": t_tree_fit,
                "pce_path_fit_sec": t_pce_path,
                "pce_sobol_ms": t_pce_sobol * 1000.0,
                "treeshap_sec": t_shap,
            }
        )

        oof_y_true[te_idx] = y_te
        oof_z_teacher[te_idx] = z_te
        oof_y_teacher[te_idx] = y_pred_t

        print(
            f"  Fold {fold_idx+1}/{DEFAULT_CONFIG.n_folds} | "
            f"Teacher Acc={teacher_folds[-1]['test_acc']:.4f} | "
            f"Tree Agr={ref_tree_folds[-1]['agreement']:.4f} R2={ref_tree_folds[-1]['logit_r2']:.4f} | "
            f"PCE Agr={ref_pce_folds[-1]['agreement']:.4f} R2={ref_pce_folds[-1]['logit_r2']:.4f} "
            f"LOO_Q2={ref_pce_folds[-1]['loo_q2']:.4f}"
        )

    # Paired statistical tests across folds (PCE-HDMR vs. Distilled Tree at reference points)
    stat_tests = {
        "pce_vs_tree_agreement": paired_fold_test(
            [r["agreement"] for r in ref_pce_folds],
            [r["agreement"] for r in ref_tree_folds],
        ),
        "pce_vs_tree_logit_r2": paired_fold_test(
            [r["logit_r2"] for r in ref_pce_folds],
            [r["logit_r2"] for r in ref_tree_folds],
        ),
        "pce_vs_tree_prob_kl": paired_fold_test(
            [r["prob_kl"] for r in ref_pce_folds],
            [r["prob_kl"] for r in ref_tree_folds],
        ),
        "pce_vs_tree_test_acc": paired_fold_test(
            [r["test_acc"] for r in ref_pce_folds],
            [r["test_acc"] for r in ref_tree_folds],
        ),
        "pce_vs_tree_test_auc": paired_fold_test(
            [r["test_auc"] for r in ref_pce_folds],
            [r["test_auc"] for r in ref_tree_folds],
        ),
        "distilled_vs_direct_tree_acc": paired_fold_test(
            [r["test_acc"] for r in ref_tree_folds],
            [r["test_acc"] for r in direct_tree_folds],
        ),
        "distilled_vs_direct_tree_agr": paired_fold_test(
            [r["agreement"] for r in ref_tree_folds],
            [r["agreement"] for r in direct_tree_folds],
        ),
        "distilled_vs_direct_pce_acc": paired_fold_test(
            [r["test_acc"] for r in ref_pce_folds],
            [r["test_acc"] for r in direct_pce_folds],
        ),
        "distilled_vs_direct_pce_agr": paired_fold_test(
            [r["agreement"] for r in ref_pce_folds],
            [r["agreement"] for r in direct_pce_folds],
        ),
        "mcnemar_pce_vs_tree_teacher_agr": mcnemar_exact_test(
            oof_y_teacher, oof_y_pce, oof_y_tree
        ),
        "mcnemar_pce_vs_tree_ground_truth": mcnemar_exact_test(
            oof_y_true, oof_y_pce, oof_y_tree
        ),
        "mcnemar_distilled_vs_direct_tree_teacher_agr": mcnemar_exact_test(
            oof_y_teacher, oof_y_tree, oof_y_direct_tree
        ),
    }

    tree_sweep_agg = [aggregate_dicts(tree_sweep_folds[d]) for d in ds_cfg.tree_depths]
    pce_sweep_agg = [aggregate_dicts(pce_sweep_folds[k]) for k in ds_cfg.pce_ks]

    result = {
        "dataset": {
            "name": ds_cfg.name,
            "openml_id": ds_cfg.openml_id,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_folds": DEFAULT_CONFIG.n_folds,
            "pos_rate": float(y.mean()),
            "median_abs_corr": float(np.median(off_corr)),
            "max_abs_corr": float(np.max(off_corr)),
            "frac_high_corr_07": float((off_corr > 0.7).mean()),
            "feature_names": feature_names,
        },
        "ref_config": {
            "tree_max_depth": ds_cfg.ref_tree_depth,
            "pce_n_terms": ds_cfg.ref_pce_k,
            "top_ks": list(ds_cfg.top_ks),
        },
        "teacher": aggregate_dicts(teacher_folds),
        "tree_sweep": tree_sweep_agg,
        "pce_sweep": pce_sweep_agg,
        "reference": {
            "tree": aggregate_dicts(ref_tree_folds),
            "pce": aggregate_dicts(ref_pce_folds),
            "direct_tree": aggregate_dicts(direct_tree_folds),
            "direct_pce": aggregate_dicts(direct_pce_folds),
            "orthogonality": aggregate_dicts(ortho_folds),
            "timing": aggregate_dicts(timing_folds),
            "agreements": {
                pair: aggregate_dicts(recs) for pair, recs in agree_folds.items()
            },
            "importance_mean": {
                "tree": np.mean(imp_tree_folds, axis=0).tolist(),
                "tree_std": np.std(imp_tree_folds, axis=0, ddof=1).tolist(),
                "pce": np.mean(imp_pce_folds, axis=0).tolist(),
                "pce_std": np.std(imp_pce_folds, axis=0, ddof=1).tolist(),
                "pce_s1": np.mean(pce_s1_folds, axis=0).tolist(),
                "pce_st": np.mean(pce_st_folds, axis=0).tolist(),
                "shap": np.mean(imp_shap_folds, axis=0).tolist(),
                "shap_std": np.std(imp_shap_folds, axis=0, ddof=1).tolist(),
            },
            "margin_failures_oof": {
                "tree": margin_failure_profile(oof_z_teacher, oof_y_teacher, oof_y_tree),
                "pce": margin_failure_profile(oof_z_teacher, oof_y_teacher, oof_y_pce),
            },
        },
        "statistical_tests": stat_tests,
    }

    print(
        f"  SUMMARY {ds_cfg.name.upper()} (5-fold mean +/- std):\n"
        f"    Teacher Acc={result['teacher']['test_acc']['mean']:.4f} +/- {result['teacher']['test_acc']['std']:.4f}\n"
        f"    Ref Tree: Agr={result['reference']['tree']['agreement']['mean']:.4f}+/-{result['reference']['tree']['agreement']['std']:.4f}, "
        f"R2={result['reference']['tree']['logit_r2']['mean']:.4f}+/-{result['reference']['tree']['logit_r2']['std']:.4f}, "
        f"Acc={result['reference']['tree']['test_acc']['mean']:.4f}+/-{result['reference']['tree']['test_acc']['std']:.4f}\n"
        f"    Ref PCE : Agr={result['reference']['pce']['agreement']['mean']:.4f}+/-{result['reference']['pce']['agreement']['std']:.4f}, "
        f"R2={result['reference']['pce']['logit_r2']['mean']:.4f}+/-{result['reference']['pce']['logit_r2']['std']:.4f}, "
        f"Acc={result['reference']['pce']['test_acc']['mean']:.4f}+/-{result['reference']['pce']['test_acc']['std']:.4f}\n"
        f"    McNemar (PCE vs Tree on Teacher Agr): n10={stat_tests['mcnemar_pce_vs_tree_teacher_agr']['n10_a_only']:.0f}, "
        f"n01={stat_tests['mcnemar_pce_vs_tree_teacher_agr']['n01_b_only']:.0f}, "
        f"p={stat_tests['mcnemar_pce_vs_tree_teacher_agr']['p_value']:.3e}"
    )
    return result


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Any] = {}
    for ds_name in ("magic", "musk"):
        all_results[ds_name] = run_dataset_cv(DEFAULT_CONFIG.datasets[ds_name])

    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved 5-fold CV results to {out_path}")


if __name__ == "__main__":
    main()
