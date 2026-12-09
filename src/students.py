"""Two canonical 2nd-order functional decomposition student families for KD.

1. DistilledEBMGA2M (Tan et al., 2018; Lou et al., 2013):
   Distills frozen teacher log-odds into Explainable Boosting Machines (GA^2M)
   with non-parametric piecewise-constant univariate shape functions f_j(x_j)
   and FAST-screened pairwise interaction surfaces f_{ij}(x_i, x_j). Supports
   both binary (1D logits) and multiclass (C-output OvR logits), pure-GAM vs.
   GA^2M comparison, and exact top-K additive-term pruning sweeps.

2. DistilledSparsePCEHDMR (Rabitz & Alis, 1999; Sudret, 2008; Blatman & Sudret, 2011):
   Distills frozen teacher log-odds into an orthonormal Legendre Polynomial Chaos
   Expansion in 2nd-order HDMR form on marginal PIT-transformed inputs, with LARS
   basis ordering, hybrid LARS-OLS refitting, analytical hat-matrix LOO Q^2,
   closed-form analytical Sobol' sensitivity indices (S1, ST), and empirical
   Gram non-orthogonality diagnostics. Supports both binary and multiclass logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from interpret.glassbox import ExplainableBoostingRegressor
from scipy.special import eval_legendre
from sklearn.linear_model import Ridge, lars_path
from sklearn.preprocessing import QuantileTransformer


def eval_orthonormal_legendre(u: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate orthonormal Legendre polynomials P_tilde_k(u) = sqrt(2k+1) P_k(u)."""
    n, d = u.shape
    out = np.empty((degree, n, d), dtype=np.float64)
    for k in range(1, degree + 1):
        out[k - 1] = np.sqrt(2.0 * k + 1.0) * eval_legendre(k, u)
    return out


class DistilledEBMGA2M:
    """Distilled Explainable Boosting Machine (GA^2M; Tan et al., 2018; Lou et al., 2013)."""

    def __init__(
        self,
        interactions: int = 20,
        max_bins: int = 128,
        outer_bags: int = 8,
        max_rounds: int = 2500,
        random_state: int = 42,
        n_jobs: int = 4,
    ) -> None:
        self.interactions = interactions
        self.max_bins = max_bins
        self.outer_bags = outer_bags
        self.max_rounds = max_rounds
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.n_features_: int = 0
        self.is_multiclass_: bool = False
        self.models_: List[ExplainableBoostingRegressor] = []
        self.term_orders_: List[np.ndarray] = []
        self.class_weights_: np.ndarray = np.array([1.0])

    def _make_ebm(self, seed: int) -> ExplainableBoostingRegressor:
        return ExplainableBoostingRegressor(
            interactions=self.interactions,
            max_bins=self.max_bins,
            outer_bags=self.outer_bags,
            max_rounds=self.max_rounds,
            random_state=seed,
            n_jobs=self.n_jobs,
        )

    def fit(self, X: np.ndarray, teacher_logits: np.ndarray) -> "DistilledEBMGA2M":
        self.n_features_ = X.shape[1]
        z = np.asarray(teacher_logits, dtype=np.float64)
        self.is_multiclass_ = z.ndim == 2
        targets = [z[:, c] for c in range(z.shape[1])] if self.is_multiclass_ else [z]

        self.models_ = []
        self.term_orders_ = []
        variances = []
        for c, y_c in enumerate(targets):
            ebm = self._make_ebm(self.random_state + 100 * c)
            ebm.fit(X, y_c)
            imps = np.asarray(ebm.term_importances(importance_type="avg_weight"), dtype=np.float64)
            order = np.argsort(imps)[::-1]
            self.models_.append(ebm)
            self.term_orders_.append(order)
            variances.append(float(np.var(y_c)))

        v = np.asarray(variances, dtype=np.float64)
        self.class_weights_ = v / np.sum(v) if np.sum(v) > 0 else np.ones_like(v) / len(v)
        return self

    def predict_logits(self, X: np.ndarray, max_terms: Optional[int] = None) -> np.ndarray:
        """Predict distilled logits, optionally retaining only top-K terms per class."""
        preds = []
        for ebm, order in zip(self.models_, self.term_orders_):
            if max_terms is None or max_terms >= len(order):
                preds.append(ebm.predict(X))
            else:
                term_scores = ebm.eval_terms(X)  # (n, n_terms)
                keep = order[:max_terms]
                preds.append(float(ebm.intercept_) + np.sum(term_scores[:, keep], axis=1))
        if self.is_multiclass_:
            return np.column_stack(preds)
        return preds[0]

    def n_total_terms(self) -> int:
        return int(round(float(np.mean([len(o) for o in self.term_orders_]))))

    def feature_importance(self, max_terms: Optional[int] = None) -> np.ndarray:
        """Normalized global feature importance from EBM shape functions & interactions.

        Aggregates each main effect f_j plus total-effect credit for any pairwise
        interaction f_{ij} (weighted across classes by teacher logit variance).
        """
        agg = np.zeros(self.n_features_, dtype=np.float64)
        for w_c, ebm, order in zip(self.class_weights_, self.models_, self.term_orders_):
            imps = np.asarray(ebm.term_importances(importance_type="avg_weight"), dtype=np.float64)
            keep = set(order[:max_terms].tolist()) if max_terms is not None else None
            feat_c = np.zeros(self.n_features_, dtype=np.float64)
            for idx, feat_tuple in enumerate(ebm.term_features_):
                if keep is not None and idx not in keep:
                    continue
                val = float(imps[idx])
                if len(feat_tuple) == 1:
                    feat_c[feat_tuple[0]] += val
                else:
                    # Split pairwise interaction equally (Shapley-consistent)
                    for j in feat_tuple:
                        feat_c[j] += 0.5 * val
            s = feat_c.sum()
            if s > 0:
                agg += w_c * (feat_c / s)
        total = agg.sum()
        return agg / total if total > 0 else np.zeros(self.n_features_, dtype=np.float64)

    def interaction_share(self, max_terms: Optional[int] = None) -> float:
        """Fraction of total EBM term importance attributable to 2nd-order interactions."""
        shares = []
        for ebm, order in zip(self.models_, self.term_orders_):
            imps = np.asarray(ebm.term_importances(importance_type="avg_weight"), dtype=np.float64)
            keep = set(order[:max_terms].tolist()) if max_terms is not None else None
            tot, inter = 0.0, 0.0
            for idx, feat_tuple in enumerate(ebm.term_features_):
                if keep is not None and idx not in keep:
                    continue
                val = float(imps[idx])
                tot += val
                if len(feat_tuple) > 1:
                    inter += val
            shares.append(inter / tot if tot > 0 else 0.0)
        return float(np.dot(self.class_weights_, shares))


@dataclass(frozen=True)
class PCEBasisTerm:
    """Multi-index descriptor for one HDMR-PCE basis function."""

    features: Tuple[int, ...]
    degrees: Tuple[int, ...]

    @property
    def order(self) -> int:
        return len(self.features)

    @property
    def total_degree(self) -> int:
        return sum(self.degrees)


class _SingleOutputSparsePCEHDMR:
    """Single-output Adaptive Sparse PCE-HDMR (Sudret, 2008; Blatman & Sudret, 2011)."""

    def __init__(
        self,
        max_degree_main: int = 4,
        max_degree_inter: int = 3,
        max_inter_features: Optional[int] = None,
        n_terms: int = 32,
        ridge_eps: float = 1e-6,
        use_pit: bool = True,
        random_state: int = 42,
    ) -> None:
        self.max_degree_main = max_degree_main
        self.max_degree_inter = max_degree_inter
        self.max_inter_features = max_inter_features
        self.n_terms = n_terms
        self.ridge_eps = ridge_eps
        self.use_pit = use_pit
        self.random_state = random_state

        self.n_features_: int = 0
        self.qt_: Optional[QuantileTransformer] = None
        self.candidate_terms_: List[PCEBasisTerm] = []
        self.lars_order_: List[int] = []
        self.active_indices_: np.ndarray = np.array([], dtype=int)
        self.intercept_: float = 0.0
        self.coefs_: np.ndarray = np.array([], dtype=np.float64)
        self.loo_mse_: float = float("nan")
        self.loo_q2_: float = float("nan")
        self._Psi_train_cache_: Optional[np.ndarray] = None
        self._y_train_cache_: Optional[np.ndarray] = None

    def _transform_to_uniform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if not self.use_pit:
            return np.asarray(X, dtype=np.float64)
        if fit:
            n_quantiles = min(1000, max(10, X.shape[0]))
            self.qt_ = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution="uniform",
                random_state=self.random_state,
            )
            u01 = self.qt_.fit_transform(X)
        else:
            assert self.qt_ is not None
            u01 = self.qt_.transform(X)
        u01 = np.clip(u01, 1e-4, 1.0 - 1e-4)
        return 2.0 * u01 - 1.0

    def _build_main_terms(self, d: int) -> List[PCEBasisTerm]:
        return [
            PCEBasisTerm(features=(j,), degrees=(k,))
            for j in range(d)
            for k in range(1, self.max_degree_main + 1)
        ]

    def _build_interaction_terms(self, selected_feats: List[int]) -> List[PCEBasisTerm]:
        terms: List[PCEBasisTerm] = []
        if self.max_degree_inter < 2:
            return terms
        m = len(selected_feats)
        for a in range(m):
            i = selected_feats[a]
            for b in range(a + 1, m):
                j = selected_feats[b]
                for k1 in range(1, self.max_degree_inter):
                    for k2 in range(1, self.max_degree_inter - k1 + 1):
                        terms.append(PCEBasisTerm(features=(i, j), degrees=(k1, k2)))
        return terms

    def _eval_design_matrix(
        self, u: np.ndarray, terms: List[PCEBasisTerm]
    ) -> np.ndarray:
        max_deg = max(self.max_degree_main, max(1, self.max_degree_inter - 1))
        leg = eval_orthonormal_legendre(u, max_deg)
        n = u.shape[0]
        Psi = np.empty((n, len(terms)), dtype=np.float64)
        for col, term in enumerate(terms):
            if term.order == 1:
                Psi[:, col] = leg[term.degrees[0] - 1, :, term.features[0]]
            else:
                i, j = term.features
                k1, k2 = term.degrees
                Psi[:, col] = leg[k1 - 1, :, i] * leg[k2 - 1, :, j]
        return Psi

    def fit_basis_and_path(
        self,
        X: np.ndarray,
        target_logits: np.ndarray,
        max_path_terms: int = 320,
        u_precomputed: Optional[np.ndarray] = None,
        qt_shared: Optional[QuantileTransformer] = None,
    ) -> "_SingleOutputSparsePCEHDMR":
        self.n_features_ = X.shape[1]
        if u_precomputed is not None:
            u = u_precomputed
            self.qt_ = qt_shared
        else:
            u = self._transform_to_uniform(X, fit=True)

        main_terms = self._build_main_terms(self.n_features_)
        if self.max_inter_features is None or self.max_inter_features >= self.n_features_:
            inter_feats = list(range(self.n_features_))
        else:
            Psi_main = self._eval_design_matrix(u, main_terms)
            y_c = target_logits - target_logits.mean()
            ridge = Ridge(alpha=1.0, fit_intercept=False)
            ridge.fit(Psi_main, y_c)
            feat_energy = np.zeros(self.n_features_, dtype=np.float64)
            for idx, term in enumerate(main_terms):
                feat_energy[term.features[0]] += ridge.coef_[idx] ** 2
            top_feats = np.argsort(feat_energy)[::-1][: self.max_inter_features]
            inter_feats = sorted(int(f) for f in top_feats)

        self.candidate_terms_ = main_terms + self._build_interaction_terms(inter_feats)
        Psi = self._eval_design_matrix(u, self.candidate_terms_)
        Psi_c = Psi - Psi.mean(axis=0, keepdims=True)
        y_c = target_logits - float(target_logits.mean())

        max_iter = min(max_path_terms, Psi.shape[1], Psi.shape[0] - 2)
        _, active, _ = lars_path(Psi_c, y_c, method="lar", max_iter=max_iter, verbose=False)
        self.lars_order_ = [int(a) for a in active]
        self._Psi_train_cache_ = Psi
        self._y_train_cache_ = np.asarray(target_logits, dtype=np.float64).copy()
        self.refit_for_k(self.n_terms)
        return self

    def refit_for_k(self, k: int) -> "_SingleOutputSparsePCEHDMR":
        assert self._Psi_train_cache_ is not None and self._y_train_cache_ is not None
        k_eff = min(k, len(self.lars_order_))
        self.n_terms = k_eff
        self.active_indices_ = np.array(self.lars_order_[:k_eff], dtype=int)

        Psi_act = self._Psi_train_cache_[:, self.active_indices_]
        y = self._y_train_cache_
        n = Psi_act.shape[0]

        X_aug = np.column_stack([np.ones(n, dtype=np.float64), Psi_act])
        reg_diag = np.zeros(k_eff + 1, dtype=np.float64)
        reg_diag[1:] = self.ridge_eps * n

        gram = X_aug.T @ X_aug + np.diag(reg_diag)
        gram_inv = np.linalg.pinv(gram)
        theta = gram_inv @ (X_aug.T @ y)
        self.intercept_ = float(theta[0])
        self.coefs_ = np.asarray(theta[1:], dtype=np.float64)

        y_hat = X_aug @ theta
        h = np.einsum("ij,jk,ik->i", X_aug, gram_inv, X_aug)
        loo_res = (y - y_hat) / np.clip(1.0 - h, 1e-8, None)
        self.loo_mse_ = float(np.mean(loo_res ** 2))
        self.loo_q2_ = float(1.0 - self.loo_mse_ / max(float(np.var(y)), 1e-12))
        return self

    def predict_logits(self, X: np.ndarray, u_precomputed: Optional[np.ndarray] = None) -> np.ndarray:
        u = u_precomputed if u_precomputed is not None else self._transform_to_uniform(X, fit=False)
        active_terms = [self.candidate_terms_[idx] for idx in self.active_indices_]
        Psi_act = self._eval_design_matrix(u, active_terms)
        return self.intercept_ + Psi_act @ self.coefs_

    def analytical_sobol_indices(self) -> Dict[str, np.ndarray]:
        d = self.n_features_
        s1_num = np.zeros(d, dtype=np.float64)
        st_num = np.zeros(d, dtype=np.float64)
        total_var = float(np.sum(self.coefs_ ** 2))
        if total_var <= 1e-15:
            z = np.zeros(d, dtype=np.float64)
            return {"S1": z, "ST": z, "ST_norm": z, "interaction_share": np.array([0.0]), "total_var": np.array([0.0])}

        inter_var = 0.0
        for coef, idx in zip(self.coefs_, self.active_indices_):
            c2 = float(coef ** 2)
            term = self.candidate_terms_[idx]
            if term.order == 1:
                s1_num[term.features[0]] += c2
                st_num[term.features[0]] += c2
            else:
                inter_var += c2
                for j in term.features:
                    st_num[j] += c2

        s1 = s1_num / total_var
        st = st_num / total_var
        st_sum = st.sum()
        st_norm = st / st_sum if st_sum > 0 else np.zeros(d, dtype=np.float64)
        return {
            "S1": s1,
            "ST": st,
            "ST_norm": st_norm,
            "interaction_share": np.array([inter_var / total_var]),
            "total_var": np.array([total_var]),
        }

    def orthogonality_diagnostic(self, X_eval: np.ndarray, u_precomputed: Optional[np.ndarray] = None) -> Dict[str, float]:
        u = u_precomputed if u_precomputed is not None else self._transform_to_uniform(X_eval, fit=False)
        active_terms = [self.candidate_terms_[idx] for idx in self.active_indices_]
        Psi = self._eval_design_matrix(u, active_terms)
        Psi_c = Psi - Psi.mean(axis=0, keepdims=True)
        G = (Psi_c.T @ Psi_c) / Psi_c.shape[0]
        k = G.shape[0]
        off = G - np.diag(np.diag(G))
        off_rms = float(np.sqrt(np.sum(off ** 2) / max(1, k * (k - 1))))
        max_off = float(np.max(np.abs(off))) if k > 1 else 0.0
        var_ana = float(np.sum(self.coefs_ ** 2))
        var_emp = float(np.var(self.predict_logits(X_eval, u_precomputed=u)))
        return {
            "off_diag_rms": off_rms,
            "max_off_diag": max_off,
            "var_analytical": var_ana,
            "var_empirical": var_emp,
            "var_ratio_emp_to_ana": var_emp / max(var_ana, 1e-12),
        }


class DistilledSparsePCEHDMR:
    """Unified binary & multiclass Adaptive Sparse PCE-HDMR student."""

    def __init__(
        self,
        max_degree_main: int = 4,
        max_degree_inter: int = 3,
        max_inter_features: Optional[int] = None,
        n_terms: int = 32,
        ridge_eps: float = 1e-6,
        use_pit: bool = True,
        random_state: int = 42,
    ) -> None:
        self.max_degree_main = max_degree_main
        self.max_degree_inter = max_degree_inter
        self.max_inter_features = max_inter_features
        self.n_terms = n_terms
        self.ridge_eps = ridge_eps
        self.use_pit = use_pit
        self.random_state = random_state

        self.n_features_: int = 0
        self.is_multiclass_: bool = False
        self.qt_: Optional[QuantileTransformer] = None
        self.models_: List[_SingleOutputSparsePCEHDMR] = []
        self.class_weights_: np.ndarray = np.array([1.0])

    def _transform_shared(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if not self.use_pit:
            return np.asarray(X, dtype=np.float64)
        if fit:
            n_q = min(1000, max(10, X.shape[0]))
            self.qt_ = QuantileTransformer(
                n_quantiles=n_q, output_distribution="uniform", random_state=self.random_state
            )
            u01 = self.qt_.fit_transform(X)
        else:
            assert self.qt_ is not None
            u01 = self.qt_.transform(X)
        return 2.0 * np.clip(u01, 1e-4, 1.0 - 1e-4) - 1.0

    def fit_basis_and_path(
        self, X: np.ndarray, teacher_logits: np.ndarray, max_path_terms: int = 320
    ) -> "DistilledSparsePCEHDMR":
        self.n_features_ = X.shape[1]
        u = self._transform_shared(X, fit=True)
        z = np.asarray(teacher_logits, dtype=np.float64)
        self.is_multiclass_ = z.ndim == 2
        targets = [z[:, c] for c in range(z.shape[1])] if self.is_multiclass_ else [z]

        self.models_ = []
        variances = []
        for c, y_c in enumerate(targets):
            m = _SingleOutputSparsePCEHDMR(
                max_degree_main=self.max_degree_main,
                max_degree_inter=self.max_degree_inter,
                max_inter_features=self.max_inter_features,
                n_terms=self.n_terms,
                ridge_eps=self.ridge_eps,
                use_pit=self.use_pit,
                random_state=self.random_state + 100 * c,
            )
            m.fit_basis_and_path(
                X, y_c, max_path_terms=max_path_terms, u_precomputed=u, qt_shared=self.qt_
            )
            self.models_.append(m)
            variances.append(float(np.var(y_c)))

        v = np.asarray(variances, dtype=np.float64)
        self.class_weights_ = v / np.sum(v) if np.sum(v) > 0 else np.ones_like(v) / len(v)
        return self

    def refit_for_k(self, k: int) -> "DistilledSparsePCEHDMR":
        self.n_terms = k
        for m in self.models_:
            m.refit_for_k(k)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        u = self._transform_shared(X, fit=False)
        preds = [m.predict_logits(X, u_precomputed=u) for m in self.models_]
        if self.is_multiclass_:
            return np.column_stack(preds)
        return preds[0]

    @property
    def complexity(self) -> int:
        return int(round(float(np.mean([len(m.active_indices_) for m in self.models_]))))

    @property
    def loo_q2_(self) -> float:
        return float(np.dot(self.class_weights_, [m.loo_q2_ for m in self.models_]))

    @property
    def loo_mse_(self) -> float:
        return float(np.mean([m.loo_mse_ for m in self.models_]))

    def analytical_sobol_indices(self) -> Dict[str, np.ndarray]:
        s1_agg = np.zeros(self.n_features_, dtype=np.float64)
        st_agg = np.zeros(self.n_features_, dtype=np.float64)
        inter_agg = 0.0
        for w_c, m in zip(self.class_weights_, self.models_):
            s = m.analytical_sobol_indices()
            s1_agg += w_c * s["S1"]
            st_agg += w_c * s["ST"]
            inter_agg += w_c * float(s["interaction_share"][0])
        st_sum = st_agg.sum()
        st_norm = st_agg / st_sum if st_sum > 0 else np.zeros(self.n_features_, dtype=np.float64)
        return {
            "S1": s1_agg,
            "ST": st_agg,
            "ST_norm": st_norm,
            "interaction_share": np.array([inter_agg]),
        }

    def feature_importance(self) -> np.ndarray:
        return self.analytical_sobol_indices()["ST_norm"]

    def orthogonality_diagnostic(self, X_eval: np.ndarray) -> Dict[str, float]:
        u = self._transform_shared(X_eval, fit=False)
        diags = [m.orthogonality_diagnostic(X_eval, u_precomputed=u) for m in self.models_]
        keys = diags[0].keys()
        return {k: float(np.dot(self.class_weights_, [d[k] for d in diags])) for k in keys}
