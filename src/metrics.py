"""Unified binary and multiclass fidelity, calibration, agreement, and statistical tests."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.special import expit, softmax
from scipy.stats import binomtest, kendalltau, spearmanr, ttest_rel, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score


def logits_to_proba(logits: np.ndarray) -> np.ndarray:
    """Convert raw teacher/student logits to probabilities.

    - Binary (1D shape `(n,)`): returns `(n, 2)` matrix `[1 - p, p]`.
    - Multiclass (2D shape `(n, C)`): returns `(n, C)` softmax probabilities.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 1:
        p1 = expit(z)
        return np.column_stack([1.0 - p1, p1])
    return softmax(z, axis=1)


def logits_to_pred(logits: np.ndarray) -> np.ndarray:
    """Convert raw logits to hard integer class labels."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 1:
        return (z >= 0.0).astype(np.int64)
    return np.argmax(z, axis=1).astype(np.int64)


def kl_categorical(p_true: np.ndarray, p_approx: np.ndarray, eps: float = 1e-7) -> float:
    """Mean categorical KL divergence D_KL(p_true || p_approx) in nats."""
    p = np.clip(p_true, eps, 1.0)
    q = np.clip(p_approx, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum(p * np.log(p / q), axis=1)))


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean Brier score (binary: standard; multiclass: mean squared error over one-hot)."""
    n, c = probs.shape
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    if c == 2:
        return float(np.mean((probs[:, 1] - y_true) ** 2))
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> float:
    """Top-label Expected Calibration Error (ECE) with uniform confidence bins."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    z_teacher: np.ndarray,
    z_student: np.ndarray,
) -> Dict[str, float]:
    """Compute fidelity (vs. frozen teacher), calibration, and predictive metrics."""
    p_teacher = logits_to_proba(z_teacher)
    p_student = logits_to_proba(z_student)
    y_teacher = logits_to_pred(z_teacher)
    y_student = logits_to_pred(z_student)
    n_classes = p_teacher.shape[1]

    if z_teacher.ndim == 1:
        logit_r2 = float(r2_score(z_teacher, z_student))
        prob_mae = float(np.mean(np.abs(p_teacher[:, 1] - p_student[:, 1])))
        test_auc = float(roc_auc_score(y_true, p_student[:, 1]))
        test_f1 = float(f1_score(y_true, y_student))
    else:
        logit_r2 = float(r2_score(z_teacher, z_student, multioutput="variance_weighted"))
        prob_mae = float(np.mean(np.abs(p_teacher - p_student)))
        test_auc = float(
            roc_auc_score(y_true, p_student, multi_class="ovr", average="macro")
        )
        test_f1 = float(f1_score(y_true, y_student, average="macro"))

    return {
        "agreement": float(np.mean(y_student == y_teacher)),
        "logit_r2": logit_r2,
        "prob_mae": prob_mae,
        "prob_kl": kl_categorical(p_teacher, p_student),
        "test_acc": float(accuracy_score(y_true, y_student)),
        "test_auc": test_auc,
        "test_f1": test_f1,
        "brier": multiclass_brier(y_true, p_student),
        "ece": expected_calibration_error(y_true, p_student),
        "n_classes": float(n_classes),
    }


def teacher_margin(z_teacher: np.ndarray) -> np.ndarray:
    """Decision confidence margin: |z_T| for binary, top1 - top2 logit for multiclass."""
    z = np.asarray(z_teacher, dtype=np.float64)
    if z.ndim == 1:
        return np.abs(z)
    part = np.sort(z, axis=1)
    return part[:, -1] - part[:, -2]


def margin_failure_profile(
    z_teacher: np.ndarray, y_teacher: np.ndarray, y_student: np.ndarray, n_bins: int = 5
) -> List[Dict[str, float]]:
    """Disagreement rate stratified by teacher margin quantile bins."""
    margins = teacher_margin(z_teacher)
    quantiles = np.quantile(margins, np.linspace(0.0, 1.0, n_bins + 1))
    disagree = (y_student != y_teacher).astype(np.float64)
    out: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = quantiles[i], quantiles[i + 1]
        mask = (margins >= lo) & (margins <= hi if i == n_bins - 1 else margins < hi)
        out.append(
            {
                "bin": i + 1,
                "margin_low": float(lo),
                "margin_high": float(hi),
                "margin_mean": float(margins[mask].mean()) if mask.any() else 0.0,
                "n_samples": int(mask.sum()),
                "disagreement_rate": float(disagree[mask].mean()) if mask.any() else 0.0,
            }
        )
    return out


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
    """Exact two-sided McNemar test comparing two classifiers against reference labels."""
    a_ok = pred_a == ref_labels
    b_ok = pred_b == ref_labels
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    n_disc = n10 + n01
    p_val = (
        1.0
        if n_disc == 0
        else float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    )
    return {"n10_a_only": float(n10), "n01_b_only": float(n01), "p_value": p_val}


def paired_fold_test(values_a: Sequence[float], values_b: Sequence[float]) -> Dict[str, float]:
    """Two-sided paired t-test and Wilcoxon signed-rank test across CV folds."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0

    if np.allclose(diff, 0.0):
        t_stat, t_p, w_p = 0.0, 1.0, 1.0
    else:
        t_res = ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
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
