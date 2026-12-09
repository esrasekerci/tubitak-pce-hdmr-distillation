"""Statistical evaluation, fidelity, calibration, and explanation-agreement metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, kendalltau, spearmanr, ttest_rel, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    r2_score,
    roc_auc_score,
)


def kl_bernoulli(p_true: np.ndarray, p_approx: np.ndarray, eps: float = 1e-7) -> float:
    """Mean binary KL divergence D_KL(p_true || p_approx) in nats."""
    p = np.clip(p_true, eps, 1.0 - eps)
    q = np.clip(p_approx, eps, 1.0 - eps)
    return float(np.mean(p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    z_teacher: np.ndarray,
    p_teacher: np.ndarray,
    y_teacher: np.ndarray,
    z_student: np.ndarray,
) -> Dict[str, float]:
    """Compute teacher-student fidelity, calibration, and ground-truth accuracy metrics."""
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
        "brier": float(brier_score_loss(y_true, p_student)),
        "ece": expected_calibration_error(y_true, p_student),
    }


def explanation_agreement(
    imp_a: np.ndarray, imp_b: np.ndarray, top_ks: Sequence[int]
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
        out[f"top{k}_jaccard"] = float(len(set_a & set_b) / len(set_a | set_b))
        out[f"top{k}_overlap"] = float(len(set_a & set_b) / k)
    return out


def mcnemar_exact_test(
    ref_labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> Dict[str, float]:
    """Exact two-sided McNemar test comparing two classifiers against reference labels.

    Counts discordant pairs:
      n10 = model A matches ref, model B does not
      n01 = model B matches ref, model A does not
    """
    a_ok = pred_a == ref_labels
    b_ok = pred_b == ref_labels
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"n10_a_only": float(n10), "n01_b_only": float(n01), "p_value": p_val}


def paired_fold_test(values_a: Sequence[float], values_b: Sequence[float]) -> Dict[str, float]:
    """Paired t-test and Wilcoxon signed-rank test across CV folds."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0

    if np.allclose(diff, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_p = 1.0
    else:
        t_res = ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
        try:
            w_p = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except ValueError:
            w_p = 1.0

    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff_a_minus_b": mean_diff,
        "std_diff": std_diff,
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
    }


def margin_failure_profile(
    z_teacher: np.ndarray, y_teacher: np.ndarray, y_student: np.ndarray, n_bins: int = 5
) -> List[Dict[str, float]]:
    """Disagreement rate stratified by teacher confidence |z_T(x)| quantile bins."""
    abs_z = np.abs(z_teacher)
    quantiles = np.quantile(abs_z, np.linspace(0.0, 1.0, n_bins + 1))
    disagree = (y_student != y_teacher).astype(np.float64)
    out: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = quantiles[i], quantiles[i + 1]
        mask = (abs_z >= lo) & (abs_z <= hi if i == n_bins - 1 else abs_z < hi)
        out.append(
            {
                "bin": i + 1,
                "z_low": float(lo),
                "z_high": float(hi),
                "z_mean": float(abs_z[mask].mean()) if mask.any() else 0.0,
                "n_samples": int(mask.sum()),
                "disagreement_rate": float(disagree[mask].mean()) if mask.any() else 0.0,
            }
        )
    return out


def aggregate_dicts(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of per-fold metric dicts into {metric: {mean, std}}."""
    keys = records[0].keys()
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary
