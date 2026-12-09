"""5-fold CV ablation: Data-Driven aPC-HDMR (Oladyshkin & Nowak, 2012),
Li et al. (2010) structural/correlative variance decomposition,
scale-matched root-Sobol' explanation agreement, and effective component counts.

Uses the exact same CV folds, random seeds, and frozen LightGBM teachers as
`src/experiments.py` so every metric is bit-for-bit comparable to the main
Distilled EBM (GA^2M) and TreeSHAP results in `results/experiment_results.json`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold

from config import DEFAULT_CONFIG, RESULTS_DIR
from datasets import get_dataset
from experiments import _extract_shap_importance, _train_frozen_teacher
from metrics import (
    aggregate_dicts,
    evaluate_predictions,
    explanation_agreement,
    logits_to_pred,
    mcnemar_exact_test,
    paired_fold_test,
)
from students import DistilledSparsePCEHDMR


def run_ablation() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ds_key, cfg in DEFAULT_CONFIG.datasets.items():
        ds = get_dataset(ds_key)
        print(f"\n=== aPC-HDMR & Theoretical Diagnostics Ablation: {ds.name} ===", flush=True)
        n_folds = DEFAULT_CONFIG.n_folds
        if ds.groups is not None:
            splitter = GroupKFold(n_splits=n_folds).split(ds.X, ds.y, groups=ds.groups)
        else:
            splitter = StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=DEFAULT_CONFIG.seed
            ).split(ds.X, ds.y)

        pit_ref_folds: List[Dict[str, float]] = []
        apc_ref_folds: List[Dict[str, float]] = []
        apc_max_folds: List[Dict[str, float]] = []

        pit_diag_folds: List[Dict[str, float]] = []
        apc_diag_folds: List[Dict[str, float]] = []

        agr_pit_var_shap: List[Dict[str, float]] = []
        agr_pit_std_shap: List[Dict[str, float]] = []
        agr_pit_cov_shap: List[Dict[str, float]] = []
        agr_apc_var_shap: List[Dict[str, float]] = []
        agr_apc_std_shap: List[Dict[str, float]] = []
        agr_apc_cov_shap: List[Dict[str, float]] = []

        apc_var_imps: List[np.ndarray] = []
        apc_std_imps: List[np.ndarray] = []
        pit_var_imps: List[np.ndarray] = []
        shap_imps: List[np.ndarray] = []

        oof_teacher = np.zeros(len(ds.y), dtype=int)
        oof_pit = np.zeros(len(ds.y), dtype=int)
        oof_apc = np.zeros(len(ds.y), dtype=int)

        max_path = max(cfg.pce_ks)
        ref_k = cfg.ref_pce_k

        for fold_idx, (tr_idx, te_idx) in enumerate(splitter):
            fold_seed = DEFAULT_CONFIG.seed + fold_idx
            X_tr, y_tr = ds.X[tr_idx], ds.y[tr_idx]
            X_te, y_te = ds.X[te_idx], ds.y[te_idx]

            teacher, _, _ = _train_frozen_teacher(X_tr, y_tr, ds.n_classes, seed=fold_seed)
            z_tr = np.asarray(teacher.predict(X_tr, raw_score=True), dtype=np.float64)
            z_te = np.asarray(teacher.predict(X_te, raw_score=True), dtype=np.float64)
            oof_teacher[te_idx] = logits_to_pred(z_te)

            if ds.n_classes > 2:
                v = np.var(z_tr, axis=0)
                c_weights = v / np.sum(v)
            else:
                c_weights = np.array([1.0])

            # 1) Standard Marginal-PIT Legendre PCE-HDMR
            pce_pit = DistilledSparsePCEHDMR(
                max_degree_main=cfg.pce_max_degree_main,
                max_degree_inter=cfg.pce_max_degree_inter,
                max_inter_features=cfg.pce_max_inter_features,
                n_terms=ref_k,
                ridge_eps=DEFAULT_CONFIG.pce_ridge_eps,
                use_pit=True,
                basis_type="legendre_pit",
                random_state=fold_seed,
            )
            t0 = time.perf_counter()
            pce_pit.fit_basis_and_path(X_tr, z_tr, max_path_terms=max_path)
            pit_fit_t = time.perf_counter() - t0
            pce_pit.refit_for_k(ref_k)
            z_pit = pce_pit.predict_logits(X_te)
            oof_pit[te_idx] = logits_to_pred(z_pit)
            m_pit = evaluate_predictions(y_te, z_te, z_pit)
            m_pit["loo_q2"] = pce_pit.loo_q2_
            m_pit["n_components"] = pce_pit.n_active_components
            m_pit["fit_time_s"] = pit_fit_t
            pit_ref_folds.append(m_pit)
            pit_diag_folds.append(pce_pit.orthogonality_diagnostic(X_te))

            # 2) Data-Driven Arbitrary Polynomial Chaos (aPC-HDMR; Oladyshkin & Nowak, 2012)
            pce_apc = DistilledSparsePCEHDMR(
                max_degree_main=cfg.pce_max_degree_main,
                max_degree_inter=cfg.pce_max_degree_inter,
                max_inter_features=cfg.pce_max_inter_features,
                n_terms=ref_k,
                ridge_eps=DEFAULT_CONFIG.pce_ridge_eps,
                use_pit=False,
                basis_type="apc",
                random_state=fold_seed,
            )
            t0 = time.perf_counter()
            pce_apc.fit_basis_and_path(X_tr, z_tr, max_path_terms=max_path)
            apc_fit_t = time.perf_counter() - t0
            pce_apc.refit_for_k(ref_k)
            z_apc = pce_apc.predict_logits(X_te)
            oof_apc[te_idx] = logits_to_pred(z_apc)
            m_apc = evaluate_predictions(y_te, z_te, z_apc)
            m_apc["loo_q2"] = pce_apc.loo_q2_
            m_apc["n_components"] = pce_apc.n_active_components
            m_apc["fit_time_s"] = apc_fit_t
            apc_ref_folds.append(m_apc)
            apc_diag_folds.append(pce_apc.orthogonality_diagnostic(X_te))

            # Max aPC
            pce_apc.refit_for_k(max_path)
            z_apc_max = pce_apc.predict_logits(X_te)
            m_apc_max = evaluate_predictions(y_te, z_te, z_apc_max)
            m_apc_max["k_actual"] = float(pce_apc.complexity)
            m_apc_max["n_components"] = pce_apc.n_active_components
            apc_max_folds.append(m_apc_max)
            pce_apc.refit_for_k(ref_k)

            # Exact TreeSHAP on identical frozen teacher
            imp_shap, _ = _extract_shap_importance(teacher, X_te, c_weights)
            shap_imps.append(imp_shap)

            # Importances: var (L2^2), std (L1-matched sqrt), and Li et al. (2010) cov-consistent
            imp_pit_var = pce_pit.feature_importance(scale="var")
            imp_pit_std = pce_pit.feature_importance(scale="std")
            imp_pit_cov = pce_pit.structural_correlative_importance(X_te)["S_tot_abs_norm"]

            imp_apc_var = pce_apc.feature_importance(scale="var")
            imp_apc_std = pce_apc.feature_importance(scale="std")
            imp_apc_cov = pce_apc.structural_correlative_importance(X_te)["S_tot_abs_norm"]

            pit_var_imps.append(imp_pit_var)
            apc_var_imps.append(imp_apc_var)
            apc_std_imps.append(imp_apc_std)

            agr_pit_var_shap.append(explanation_agreement(imp_pit_var, imp_shap, cfg.top_ks))
            agr_pit_std_shap.append(explanation_agreement(imp_pit_std, imp_shap, cfg.top_ks))
            agr_pit_cov_shap.append(explanation_agreement(imp_pit_cov, imp_shap, cfg.top_ks))
            agr_apc_var_shap.append(explanation_agreement(imp_apc_var, imp_shap, cfg.top_ks))
            agr_apc_std_shap.append(explanation_agreement(imp_apc_std, imp_shap, cfg.top_ks))
            agr_apc_cov_shap.append(explanation_agreement(imp_apc_cov, imp_shap, cfg.top_ks))

            print(
                f"  Fold {fold_idx+1}: PIT Agr={m_pit['agreement']:.4f} R2={m_pit['logit_r2']:.4f} "
                f"(comp={m_pit['n_components']:.1f}) | "
                f"aPC Agr={m_apc['agreement']:.4f} R2={m_apc['logit_r2']:.4f} "
                f"(comp={m_apc['n_components']:.1f}) | "
                f"Cos(PIT_v)={agr_pit_var_shap[-1]['cosine_sim']:.3f} "
                f"Cos(PIT_s)={agr_pit_std_shap[-1]['cosine_sim']:.3f} "
                f"Cos(aPC_s)={agr_apc_std_shap[-1]['cosine_sim']:.3f} "
                f"Rho(aPC)={agr_apc_std_shap[-1]['spearman_rho']:.3f}",
                flush=True,
            )

        tests_apc_vs_pit = {
            metric: paired_fold_test(
                [f[metric] for f in apc_ref_folds],
                [f[metric] for f in pit_ref_folds],
            )
            for metric in ["agreement", "logit_r2", "prob_kl", "test_acc", "test_auc"]
        }
        tests_apc_vs_pit["mcnemar_teacher_agreement"] = mcnemar_exact_test(
            oof_teacher, oof_apc, oof_pit
        )

        out[ds_key] = {
            "ref_k": ref_k,
            "pit_ref": aggregate_dicts(pit_ref_folds),
            "apc_ref": aggregate_dicts(apc_ref_folds),
            "apc_max": aggregate_dicts(apc_max_folds),
            "pit_diagnostics": aggregate_dicts(pit_diag_folds),
            "apc_diagnostics": aggregate_dicts(apc_diag_folds),
            "tests_apc_vs_pit": tests_apc_vs_pit,
            "agreement_vs_treeshap": {
                "pit_var_L2sq": aggregate_dicts(agr_pit_var_shap),
                "pit_std_L1matched": aggregate_dicts(agr_pit_std_shap),
                "pit_cov_Li2010": aggregate_dicts(agr_pit_cov_shap),
                "apc_var_L2sq": aggregate_dicts(agr_apc_var_shap),
                "apc_std_L1matched": aggregate_dicts(agr_apc_std_shap),
                "apc_cov_Li2010": aggregate_dicts(agr_apc_cov_shap),
            },
            "feature_names": ds.feature_names,
            "mean_importances": {
                "treeshap": np.mean(shap_imps, axis=0).tolist(),
                "pit_var": np.mean(pit_var_imps, axis=0).tolist(),
                "apc_var": np.mean(apc_var_imps, axis=0).tolist(),
                "apc_std": np.mean(apc_std_imps, axis=0).tolist(),
            },
        }

    save_path = RESULTS_DIR / "apc_ablation_results.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved ablation results to {save_path}")
    return out


if __name__ == "__main__":
    run_ablation()
