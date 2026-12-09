"""IEEE Q1 5-fold CV distillation pipeline: Distilled EBM (GA^2M) vs. Sparse PCE-HDMR.

Benchmarks:
  1. Credit Default (n=30,000, d=23, binary): 5-fold StratifiedKFold.
  2. UCI HAR Smartphones (n=10,299, d=561, 6-class, 30 subjects): 5-fold
     subject-disjoint GroupKFold (zero subject/time-window leakage).

Per fold:
  - Trains and freezes a LightGBM teacher using inner-validation early stopping.
  - Distills teacher log-odds z_T(x) into:
      (1) Distilled EBM / GA^2M (Tan et al., 2018; Lou et al., 2013) + term sweep.
      (2) Distilled Sparse PCE-HDMR (Sudret, 2008; Blatman & Sudret, 2011) + K sweep.
  - Evaluates a direct-supervised EBM classifier control on hard labels y_train.
  - Computes exact TreeSHAP global attributions on the frozen teacher (log-odds).
  - Aggregates 5-fold mean +/- SD, paired t-tests, Wilcoxon signed-rank tests,
    exact two-sided McNemar tests on pooled OOF predictions, PCE Gram orthogonality
    diagnostics, OOF margin-stratified failure profiles, and wall-clock runtimes.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import shap
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from config import DEFAULT_CONFIG, DatasetExperimentConfig, RESULTS_DIR
from datasets import TabularDataset, get_dataset
from metrics import (
    aggregate_dicts,
    evaluate_predictions,
    expected_calibration_error,
    explanation_agreement,
    logits_to_pred,
    logits_to_proba,
    margin_failure_profile,
    mcnemar_exact_test,
    multiclass_brier,
    paired_fold_test,
)
from students import DistilledEBMGA2M, DistilledSparsePCEHDMR


def _train_frozen_teacher(
    X_train: np.ndarray, y_train: np.ndarray, n_classes: int, seed: int
) -> tuple[lgb.LGBMClassifier, float, int]:
    """Train LightGBM teacher with inner-validation early stopping, then freeze."""
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train,
        y_train,
        test_size=DEFAULT_CONFIG.inner_val_fraction,
        stratify=y_train,
        random_state=seed,
    )
    params = dict(DEFAULT_CONFIG.teacher_params)
    if n_classes > 2:
        params["objective"] = "multiclass"
        params["num_class"] = n_classes
    else:
        params["objective"] = "binary"

    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(**params, random_state=seed)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_es, y_es)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    elapsed = time.perf_counter() - t0
    best_iter = int(model.best_iteration_ or params["n_estimators"])
    return model, elapsed, best_iter


def _extract_shap_importance(
    teacher: lgb.LGBMClassifier, X_eval: np.ndarray, class_weights: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute variance-weighted mean |TreeSHAP| global importances in log-odds space."""
    t0 = time.perf_counter()
    explainer = shap.TreeExplainer(teacher)
    vals = explainer.shap_values(X_eval)

    if isinstance(vals, list):
        if len(vals) == 2:
            raw = np.mean(np.abs(vals[1]), axis=0)
        else:
            per_c = [np.mean(np.abs(v), axis=0) for v in vals]
            norm_c = [v / np.sum(v) if np.sum(v) > 0 else v for v in per_c]
            raw = np.sum([w * v for w, v in zip(class_weights, norm_c)], axis=0)
    elif vals.ndim == 3:
        if vals.shape[2] == 2:
            raw = np.mean(np.abs(vals[:, :, 1]), axis=0)
        else:
            per_c = [np.mean(np.abs(vals[:, :, c]), axis=0) for c in range(vals.shape[2])]
            norm_c = [v / np.sum(v) if np.sum(v) > 0 else v for v in per_c]
            raw = np.sum([w * v for w, v in zip(class_weights, norm_c)], axis=0)
    else:
        raw = np.mean(np.abs(vals), axis=0)

    elapsed = time.perf_counter() - t0
    total = float(np.sum(raw))
    return (raw / total if total > 0 else np.zeros_like(raw)), elapsed


def _teacher_metrics(y_true: np.ndarray, z_te: np.ndarray, n_classes: int) -> Dict[str, float]:
    p_te = logits_to_proba(z_te)
    y_pred = logits_to_pred(z_te)
    if n_classes == 2:
        auc = float(roc_auc_score(y_true, p_te[:, 1]))
        f1 = float(f1_score(y_true, y_pred))
    else:
        auc = float(roc_auc_score(y_true, p_te, multi_class="ovr", average="macro"))
        f1 = float(f1_score(y_true, y_pred, average="macro"))
    return {
        "test_acc": float(accuracy_score(y_true, y_pred)),
        "test_auc": auc,
        "test_f1": f1,
        "brier": multiclass_brier(y_true, p_te),
        "ece": expected_calibration_error(y_true, p_te),
    }


def run_dataset_cv(ds_cfg: DatasetExperimentConfig) -> Dict[str, Any]:
    """Execute 5-fold CV (StratifiedKFold for Credit Default; GroupKFold for HAR)."""
    ds: TabularDataset = get_dataset(ds_cfg.name)
    cv_mode = "5-fold Subject-Disjoint GroupKFold" if ds.groups is not None else "5-fold StratifiedKFold"
    print(f"\n=== {cv_mode} on {ds.name.upper()} (n={ds.n_samples}, d={ds.n_features}, C={ds.n_classes}) ===")

    corr = np.corrcoef(ds.X, rowvar=False)
    off_corr = np.abs(corr[np.triu_indices_from(corr, k=1)])

    if ds.groups is not None:
        splitter = GroupKFold(n_splits=DEFAULT_CONFIG.n_folds)
        splits = list(splitter.split(ds.X, ds.y, groups=ds.groups))
    else:
        splitter = StratifiedKFold(
            n_splits=DEFAULT_CONFIG.n_folds, shuffle=True, random_state=DEFAULT_CONFIG.seed
        )
        splits = list(splitter.split(ds.X, ds.y))

    teacher_folds: List[Dict[str, float]] = []
    ebm_sweep_folds: Dict[int, List[Dict[str, float]]] = {k: [] for k in ds_cfg.ebm_term_ks}
    pce_sweep_folds: Dict[int, List[Dict[str, float]]] = {k: [] for k in ds_cfg.pce_ks}

    ref_ebm_folds: List[Dict[str, float]] = []
    full_ebm_folds: List[Dict[str, float]] = []
    ref_pce_folds: List[Dict[str, float]] = []
    direct_ebm_folds: List[Dict[str, float]] = []
    ortho_folds: List[Dict[str, float]] = []
    timing_folds: List[Dict[str, float]] = []
    agree_folds: Dict[str, List[Dict[str, float]]] = {
        "ebm_vs_pce": [],
        "ebm_vs_shap": [],
        "pce_vs_shap": [],
    }

    imp_ebm_folds: List[np.ndarray] = []
    imp_pce_folds: List[np.ndarray] = []
    imp_shap_folds: List[np.ndarray] = []

    oof_y_true = np.empty(ds.n_samples, dtype=np.int64)
    oof_z_teacher = (
        np.empty((ds.n_samples, ds.n_classes), dtype=np.float64)
        if ds.n_classes > 2
        else np.empty(ds.n_samples, dtype=np.float64)
    )
    oof_y_teacher = np.empty(ds.n_samples, dtype=np.int64)
    oof_y_ebm_ref = np.empty(ds.n_samples, dtype=np.int64)
    oof_y_ebm_full = np.empty(ds.n_samples, dtype=np.int64)
    oof_y_pce_ref = np.empty(ds.n_samples, dtype=np.int64)
    oof_y_direct_ebm = np.empty(ds.n_samples, dtype=np.int64)

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        fold_seed = DEFAULT_CONFIG.seed + fold_idx
        X_tr, y_tr = ds.X[tr_idx], ds.y[tr_idx]
        X_te, y_te = ds.X[te_idx], ds.y[te_idx]

        # 1. Train & freeze teacher
        teacher, t_teacher, best_iter = _train_frozen_teacher(X_tr, y_tr, ds.n_classes, seed=fold_seed)
        z_tr = teacher.predict(X_tr, raw_score=True)
        z_te = teacher.predict(X_te, raw_score=True)
        y_pred_t = logits_to_pred(z_te)

        t_m = _teacher_metrics(y_te, z_te, ds.n_classes)
        t_m["best_iter"] = float(best_iter)
        t_m["fit_sec"] = float(t_teacher)
        teacher_folds.append(t_m)

        # Class weights by teacher logit variance (used consistently by EBM, PCE, TreeSHAP)
        if ds.n_classes > 2:
            v = np.var(z_tr, axis=0)
            c_weights = v / np.sum(v)
        else:
            c_weights = np.array([1.0])

        # 2. Exact TreeSHAP on frozen teacher
        shap_imp, t_shap = _extract_shap_importance(teacher, X_te, c_weights)
        imp_shap_folds.append(shap_imp)

        # 3. Direct-supervised EBM classifier control (Tan et al., 2018 Distill-and-Compare)
        dir_ebm = ExplainableBoostingClassifier(
            interactions=ds_cfg.ebm_interactions if ds.n_classes == 2 else 0,
            max_bins=ds_cfg.ebm_max_bins,
            outer_bags=ds_cfg.ebm_outer_bags,
            max_rounds=ds_cfg.ebm_max_rounds,
            random_state=fold_seed,
            n_jobs=4,
        )
        dir_ebm.fit(X_tr, y_tr)
        p_dir = np.clip(dir_ebm.predict_proba(X_te), 1e-6, 1.0 - 1e-6)
        z_dir = np.log(p_dir[:, 1] / p_dir[:, 0]) if ds.n_classes == 2 else np.log(p_dir)
        direct_ebm_folds.append(evaluate_predictions(y_te, z_te, z_dir))
        oof_y_direct_ebm[te_idx] = dir_ebm.predict(X_te)

        # 4. Student 1: Distilled EBM (GA^2M) + top-K active-term sweep
        t0 = time.perf_counter()
        ebm = DistilledEBMGA2M(
            interactions=ds_cfg.ebm_interactions,
            max_bins=ds_cfg.ebm_max_bins,
            outer_bags=ds_cfg.ebm_outer_bags,
            max_rounds=ds_cfg.ebm_max_rounds,
            random_state=fold_seed,
            n_jobs=4,
        )
        ebm.fit(X_tr, z_tr)
        t_ebm_fit = time.perf_counter() - t0

        t_e0 = time.perf_counter()
        _ = ebm.feature_importance(max_terms=ds_cfg.ref_ebm_k)
        t_ebm_expl = (time.perf_counter() - t_e0) * 1000.0

        ref_ebm_imp = np.zeros(ds.n_features, dtype=np.float64)
        for k in ds_cfg.ebm_term_ks:
            k_eff = min(k, ebm.n_total_terms())
            z_s = ebm.predict_logits(X_te, max_terms=k_eff)
            m = evaluate_predictions(y_te, z_te, z_s)
            imp = ebm.feature_importance(max_terms=k_eff)
            agr = explanation_agreement(imp, shap_imp, ds_cfg.top_ks)
            row = {
                "n_terms": float(k_eff),
                "interaction_share": ebm.interaction_share(max_terms=k_eff),
                **m,
                "spearman_vs_shap": agr["spearman_rho"],
                "kendall_vs_shap": agr["kendall_tau"],
                "cosine_vs_shap": agr["cosine_sim"],
            }
            ebm_sweep_folds[k].append(row)
            if k == ds_cfg.ref_ebm_k:
                ref_ebm_folds.append(row)
                ref_ebm_imp = imp
                oof_y_ebm_ref[te_idx] = logits_to_pred(z_s)
            if k == ds_cfg.ebm_term_ks[-1]:
                full_ebm_folds.append(row)
                oof_y_ebm_full[te_idx] = logits_to_pred(z_s)

        # 5. Student 2: Distilled Sparse PCE-HDMR + K sweep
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
        t_pce_fit = time.perf_counter() - t0

        ref_pce_imp = np.zeros(ds.n_features, dtype=np.float64)
        t_pce_sobol = 0.0
        for k in ds_cfg.pce_ks:
            pce.refit_for_k(k)
            z_s = pce.predict_logits(X_te)
            m = evaluate_predictions(y_te, z_te, z_s)
            t_s0 = time.perf_counter()
            sobol = pce.analytical_sobol_indices()
            sobol_ms = (time.perf_counter() - t_s0) * 1000.0
            imp = sobol["ST_norm"]
            agr = explanation_agreement(imp, shap_imp, ds_cfg.top_ks)
            row = {
                "n_terms": float(pce.complexity),
                "loo_q2": float(pce.loo_q2_),
                "interaction_share": float(sobol["interaction_share"][0]),
                **m,
                "spearman_vs_shap": agr["spearman_rho"],
                "kendall_vs_shap": agr["kendall_tau"],
                "cosine_vs_shap": agr["cosine_sim"],
            }
            pce_sweep_folds[k].append(row)
            if k == ds_cfg.ref_pce_k:
                t_pce_sobol = sobol_ms
                ref_pce_folds.append(row)
                ref_pce_imp = imp
                ortho_folds.append(pce.orthogonality_diagnostic(X_te))
                oof_y_pce_ref[te_idx] = logits_to_pred(z_s)

        imp_ebm_folds.append(ref_ebm_imp)
        imp_pce_folds.append(ref_pce_imp)

        agree_folds["ebm_vs_pce"].append(
            explanation_agreement(ref_ebm_imp, ref_pce_imp, ds_cfg.top_ks)
        )
        agree_folds["ebm_vs_shap"].append(
            explanation_agreement(ref_ebm_imp, shap_imp, ds_cfg.top_ks)
        )
        agree_folds["pce_vs_shap"].append(
            explanation_agreement(ref_pce_imp, shap_imp, ds_cfg.top_ks)
        )
        timing_folds.append(
            {
                "teacher_fit_sec": t_teacher,
                "ebm_fit_sec": t_ebm_fit,
                "ebm_expl_ms": t_ebm_expl,
                "pce_fit_sec": t_pce_fit,
                "pce_sobol_ms": t_pce_sobol,
                "treeshap_sec": t_shap,
            }
        )

        oof_y_true[te_idx] = y_te
        oof_z_teacher[te_idx] = z_te
        oof_y_teacher[te_idx] = y_pred_t

        print(
            f"  Fold {fold_idx+1}/5 | Teach Acc={t_m['test_acc']:.4f} | "
            f"EBM(K={ds_cfg.ref_ebm_k}) Agr={ref_ebm_folds[-1]['agreement']:.4f} R2={ref_ebm_folds[-1]['logit_r2']:.4f} | "
            f"PCE(K={ds_cfg.ref_pce_k}) Agr={ref_pce_folds[-1]['agreement']:.4f} R2={ref_pce_folds[-1]['logit_r2']:.4f} "
            f"LOO={ref_pce_folds[-1]['loo_q2']:.4f}"
        )

    # Statistical tests (EBM vs. PCE-HDMR at matched reference complexity K)
    stat_tests = {
        "ebm_vs_pce_agreement": paired_fold_test(
            [r["agreement"] for r in ref_ebm_folds],
            [r["agreement"] for r in ref_pce_folds],
        ),
        "ebm_vs_pce_logit_r2": paired_fold_test(
            [r["logit_r2"] for r in ref_ebm_folds],
            [r["logit_r2"] for r in ref_pce_folds],
        ),
        "ebm_vs_pce_prob_kl": paired_fold_test(
            [r["prob_kl"] for r in ref_ebm_folds],
            [r["prob_kl"] for r in ref_pce_folds],
        ),
        "ebm_vs_pce_test_acc": paired_fold_test(
            [r["test_acc"] for r in ref_ebm_folds],
            [r["test_acc"] for r in ref_pce_folds],
        ),
        "ebm_vs_pce_test_auc": paired_fold_test(
            [r["test_auc"] for r in ref_ebm_folds],
            [r["test_auc"] for r in ref_pce_folds],
        ),
        "distilled_full_vs_direct_ebm_acc": paired_fold_test(
            [r["test_acc"] for r in full_ebm_folds],
            [r["test_acc"] for r in direct_ebm_folds],
        ),
        "distilled_full_vs_direct_ebm_r2": paired_fold_test(
            [r["logit_r2"] for r in full_ebm_folds],
            [r["logit_r2"] for r in direct_ebm_folds],
        ),
        "mcnemar_ebm_vs_pce_teacher_agr": mcnemar_exact_test(
            oof_y_teacher, oof_y_ebm_ref, oof_y_pce_ref
        ),
        "mcnemar_ebm_vs_pce_ground_truth": mcnemar_exact_test(
            oof_y_true, oof_y_ebm_ref, oof_y_pce_ref
        ),
    }

    result = {
        "dataset": {
            "name": ds.name,
            "cv_mode": cv_mode,
            "n_samples": ds.n_samples,
            "n_features": ds.n_features,
            "n_classes": ds.n_classes,
            "class_names": ds.class_names,
            "n_groups": int(len(np.unique(ds.groups))) if ds.groups is not None else 0,
            "median_abs_corr": float(np.median(off_corr)),
            "max_abs_corr": float(np.max(off_corr)),
            "frac_high_corr_07": float((off_corr > 0.7).mean()),
            "feature_names": ds.feature_names,
        },
        "ref_config": {
            "ebm_k": ds_cfg.ref_ebm_k,
            "pce_k": ds_cfg.ref_pce_k,
            "top_ks": list(ds_cfg.top_ks),
        },
        "teacher": aggregate_dicts(teacher_folds),
        "ebm_sweep": [aggregate_dicts(ebm_sweep_folds[k]) for k in ds_cfg.ebm_term_ks],
        "pce_sweep": [aggregate_dicts(pce_sweep_folds[k]) for k in ds_cfg.pce_ks],
        "reference": {
            "ebm": aggregate_dicts(ref_ebm_folds),
            "ebm_full": aggregate_dicts(full_ebm_folds),
            "pce": aggregate_dicts(ref_pce_folds),
            "direct_ebm": aggregate_dicts(direct_ebm_folds),
            "orthogonality": aggregate_dicts(ortho_folds),
            "timing": aggregate_dicts(timing_folds),
            "agreements": {
                pair: aggregate_dicts(recs) for pair, recs in agree_folds.items()
            },
            "importance_mean": {
                "ebm": np.mean(imp_ebm_folds, axis=0).tolist(),
                "ebm_std": np.std(imp_ebm_folds, axis=0, ddof=1).tolist(),
                "pce": np.mean(imp_pce_folds, axis=0).tolist(),
                "pce_std": np.std(imp_pce_folds, axis=0, ddof=1).tolist(),
                "shap": np.mean(imp_shap_folds, axis=0).tolist(),
                "shap_std": np.std(imp_shap_folds, axis=0, ddof=1).tolist(),
            },
            "margin_failures_oof": {
                "ebm": margin_failure_profile(oof_z_teacher, oof_y_teacher, oof_y_ebm_ref),
                "pce": margin_failure_profile(oof_z_teacher, oof_y_teacher, oof_y_pce_ref),
            },
        },
        "statistical_tests": stat_tests,
    }

    print(
        f"  SUMMARY {ds.name.upper()} (5-fold mean +/- std):\n"
        f"    Teacher : Acc={result['teacher']['test_acc']['mean']:.4f}+/-{result['teacher']['test_acc']['std']:.4f}, "
        f"AUC={result['teacher']['test_auc']['mean']:.4f}\n"
        f"    Ref EBM : Agr={result['reference']['ebm']['agreement']['mean']:.4f}+/-{result['reference']['ebm']['agreement']['std']:.4f}, "
        f"R2={result['reference']['ebm']['logit_r2']['mean']:.4f}+/-{result['reference']['ebm']['logit_r2']['std']:.4f}, "
        f"KL={result['reference']['ebm']['prob_kl']['mean']:.4f}\n"
        f"    Ref PCE : Agr={result['reference']['pce']['agreement']['mean']:.4f}+/-{result['reference']['pce']['agreement']['std']:.4f}, "
        f"R2={result['reference']['pce']['logit_r2']['mean']:.4f}+/-{result['reference']['pce']['logit_r2']['std']:.4f}, "
        f"KL={result['reference']['pce']['prob_kl']['mean']:.4f}\n"
        f"    McNemar (EBM vs PCE on Teacher Agr): n10={stat_tests['mcnemar_ebm_vs_pce_teacher_agr']['n10_a_only']:.0f}, "
        f"n01={stat_tests['mcnemar_ebm_vs_pce_teacher_agr']['n01_b_only']:.0f}, "
        f"p={stat_tests['mcnemar_ebm_vs_pce_teacher_agr']['p_value']:.3e}"
    )
    return result


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Any] = {}
    for ds_name in ("credit_default", "har"):
        all_results[ds_name] = run_dataset_cv(DEFAULT_CONFIG.datasets[ds_name])

    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all 5-fold CV results to {out_path}")


if __name__ == "__main__":
    main()
