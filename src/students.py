"""Interpretable student models for black-box knowledge distillation.

Implements two contrasting interpretable student families grounded in the literature:
1. DistilledDecisionTree: CART regression tree trained on continuous teacher log-odds
   (response-based logit distillation / model compression: Bucilua et al., 2006;
   Gou et al., 2021). Interpretability knob: max_depth / leaf count L.
2. DistilledSparsePCEHDMR: Adaptive Sparse Polynomial Chaos Expansion organized in
   2nd-order HDMR form (Rabitz & Alis, 1999; Sudret, 2008; Blatman & Sudret, 2011),
   using orthonormal Legendre polynomials on marginal PIT-transformed inputs,
   Least Angle Regression (LARS) term ordering, hybrid LARS-OLS refitting, analytical
   hat-matrix Leave-One-Out (LOO) cross-validation error (Blatman & Sudret, 2011),
   and closed-form analytical Sobol' sensitivity indices (Sudret, 2008).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import eval_legendre, expit
from sklearn.linear_model import Ridge, lars_path
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeRegressor


def eval_orthonormal_legendre(u: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate orthonormal Legendre polynomials P_tilde_k(u) for k=1..degree.

    With respect to Uniform[-1, 1] (density 1/2), P_tilde_k(u) = sqrt(2k+1) * P_k(u)
    satisfies E[P_tilde_k(U) * P_tilde_l(U)] = delta_{kl} and E[P_tilde_k(U)] = 0.
    """
    n, d = u.shape
    out = np.empty((degree, n, d), dtype=np.float64)
    for k in range(1, degree + 1):
        out[k - 1] = np.sqrt(2.0 * k + 1.0) * eval_legendre(k, u)
    return out


class DistilledDecisionTree:
    """Depth-bounded CART student distilled from a frozen teacher's log-odds."""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_leaf: int = 10,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.tree = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, target_logits: np.ndarray) -> "DistilledDecisionTree":
        self.n_features_ = X.shape[1]
        self.tree.fit(X, target_logits)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return self.tree.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return expit(self.predict_logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_logits(X) >= 0.0).astype(np.int64)

    @property
    def n_leaves(self) -> int:
        return int(self.tree.get_n_leaves())

    @property
    def actual_depth(self) -> int:
        return int(self.tree.get_depth())

    @property
    def complexity(self) -> int:
        return self.n_leaves

    def feature_importance(self) -> np.ndarray:
        """Normalized variance-reduction (impurity) feature importances."""
        imp = np.asarray(self.tree.feature_importances_, dtype=np.float64)
        total = imp.sum()
        return imp / total if total > 0 else np.zeros(self.n_features_, dtype=np.float64)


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


class DistilledSparsePCEHDMR:
    """Adaptive Sparse Polynomial Chaos Expansion in 2nd-order HDMR form.

    Follows Sudret (2008) and Blatman & Sudret (2011):
      - Marginal PIT (or identity if inputs are already Uniform[-1, 1]) maps X -> U in [-1, 1]^d.
      - Orthonormal Legendre basis organized into 1st-order main effects and 2nd-order
        pairwise interactions (with optional hierarchical heredity screening for high d).
      - LARS path ranks basis terms; hybrid LARS-OLS refits the top-K active terms.
      - Computes exact analytical Leave-One-Out (LOO) error via the hat matrix diagonal
        (Blatman & Sudret, 2011, Eqs. 27-28) and analytical Sobol' indices (Sudret, 2008).
    """

    def __init__(
        self,
        max_degree_main: int = 5,
        max_degree_inter: int = 4,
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
        terms: List[PCEBasisTerm] = []
        for j in range(d):
            for k in range(1, self.max_degree_main + 1):
                terms.append(PCEBasisTerm(features=(j,), degrees=(k,)))
        return terms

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
                j = term.features[0]
                k = term.degrees[0]
                Psi[:, col] = leg[k - 1, :, j]
            else:
                i, j = term.features
                k1, k2 = term.degrees
                Psi[:, col] = leg[k1 - 1, :, i] * leg[k2 - 1, :, j]
        return Psi

    def fit_basis_and_path(
        self, X: np.ndarray, target_logits: np.ndarray, max_path_terms: int = 360
    ) -> "DistilledSparsePCEHDMR":
        """Fit marginal PIT, build candidate HDMR-PCE basis, and compute LARS path."""
        self.n_features_ = X.shape[1]
        u = self._transform_to_uniform(X, fit=True)

        main_terms = self._build_main_terms(self.n_features_)

        if self.max_inter_features is None or self.max_inter_features >= self.n_features_:
            inter_feats = list(range(self.n_features_))
        else:
            # Two-stage hierarchical heredity screening via main-effect ridge energy
            Psi_main = self._eval_design_matrix(u, main_terms)
            y_c = target_logits - target_logits.mean()
            ridge = Ridge(alpha=1.0, fit_intercept=False)
            ridge.fit(Psi_main, y_c)
            feat_energy = np.zeros(self.n_features_, dtype=np.float64)
            for idx, term in enumerate(main_terms):
                feat_energy[term.features[0]] += ridge.coef_[idx] ** 2
            top_feats = np.argsort(feat_energy)[::-1][: self.max_inter_features]
            inter_feats = sorted(int(f) for f in top_feats)

        inter_terms = self._build_interaction_terms(inter_feats)
        self.candidate_terms_ = main_terms + inter_terms

        Psi = self._eval_design_matrix(u, self.candidate_terms_)
        Psi_c = Psi - Psi.mean(axis=0, keepdims=True)
        y_c = target_logits - float(target_logits.mean())

        max_iter = min(max_path_terms, Psi.shape[1], Psi.shape[0] - 2)
        _, active, _ = lars_path(
            Psi_c, y_c, method="lar", max_iter=max_iter, verbose=False
        )
        self.lars_order_ = [int(a) for a in active]
        self._Psi_train_cache_ = Psi
        self._y_train_cache_ = np.asarray(target_logits, dtype=np.float64).copy()

        self.refit_for_k(self.n_terms)
        return self

    def refit_for_k(self, k: int) -> "DistilledSparsePCEHDMR":
        """Refit top-k LARS terms via hybrid LARS-OLS and compute exact analytical LOO."""
        assert self._Psi_train_cache_ is not None and self._y_train_cache_ is not None
        k_eff = min(k, len(self.lars_order_))
        self.n_terms = k_eff
        self.active_indices_ = np.array(self.lars_order_[:k_eff], dtype=int)

        Psi_act = self._Psi_train_cache_[:, self.active_indices_]
        y = self._y_train_cache_
        n = Psi_act.shape[0]

        # Augment with intercept column for closed-form regularized OLS and exact hat matrix
        X_aug = np.column_stack([np.ones(n, dtype=np.float64), Psi_act])
        reg_diag = np.zeros(k_eff + 1, dtype=np.float64)
        reg_diag[1:] = self.ridge_eps * n

        gram = X_aug.T @ X_aug + np.diag(reg_diag)
        gram_inv = np.linalg.pinv(gram)
        theta = gram_inv @ (X_aug.T @ y)
        self.intercept_ = float(theta[0])
        self.coefs_ = np.asarray(theta[1:], dtype=np.float64)

        # Analytical Leave-One-Out (LOO) error via hat matrix diagonal (Blatman & Sudret, 2011)
        y_hat = X_aug @ theta
        h = np.einsum("ij,jk,ik->i", X_aug, gram_inv, X_aug)
        denom = np.clip(1.0 - h, 1e-8, None)
        loo_residuals = (y - y_hat) / denom
        self.loo_mse_ = float(np.mean(loo_residuals ** 2))
        y_var = float(np.var(y))
        self.loo_q2_ = float(1.0 - self.loo_mse_ / max(y_var, 1e-12))
        return self

    def fit(self, X: np.ndarray, target_logits: np.ndarray) -> "DistilledSparsePCEHDMR":
        return self.fit_basis_and_path(
            X, target_logits, max_path_terms=max(self.n_terms + 10, 100)
        )

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        u = self._transform_to_uniform(X, fit=False)
        active_terms = [self.candidate_terms_[idx] for idx in self.active_indices_]
        Psi_act = self._eval_design_matrix(u, active_terms)
        return self.intercept_ + Psi_act @ self.coefs_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return expit(self.predict_logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_logits(X) >= 0.0).astype(np.int64)

    @property
    def complexity(self) -> int:
        return int(len(self.active_indices_))

    def analytical_sobol_indices(self) -> Dict[str, np.ndarray]:
        """Compute analytical first-order (S1) and total-order (ST) Sobol' indices (Sudret, 2008)."""
        d = self.n_features_
        s1_num = np.zeros(d, dtype=np.float64)
        st_num = np.zeros(d, dtype=np.float64)
        total_var = float(np.sum(self.coefs_ ** 2))

        if total_var <= 1e-15:
            zeros = np.zeros(d, dtype=np.float64)
            return {
                "S1": zeros,
                "ST": zeros,
                "ST_norm": zeros,
                "interaction_share": np.array([0.0]),
            }

        inter_var = 0.0
        for coef, idx in zip(self.coefs_, self.active_indices_):
            c2 = float(coef ** 2)
            term = self.candidate_terms_[idx]
            if term.order == 1:
                j = term.features[0]
                s1_num[j] += c2
                st_num[j] += c2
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
        }

    def feature_importance(self) -> np.ndarray:
        return self.analytical_sobol_indices()["ST_norm"]

    def basis_summary(self) -> Dict[str, int]:
        n_main = 0
        n_inter = 0
        feats_used = set()
        for idx in self.active_indices_:
            term = self.candidate_terms_[idx]
            if term.order == 1:
                n_main += 1
            else:
                n_inter += 1
            feats_used.update(term.features)
        return {
            "n_main_terms": n_main,
            "n_inter_terms": n_inter,
            "n_unique_features": len(feats_used),
        }

    def orthogonality_diagnostic(self, X_eval: np.ndarray) -> Dict[str, float]:
        """Quantify departure from orthogonality of active PCE basis under empirical inputs."""
        u = self._transform_to_uniform(X_eval, fit=False)
        active_terms = [self.candidate_terms_[idx] for idx in self.active_indices_]
        Psi = self._eval_design_matrix(u, active_terms)
        Psi_c = Psi - Psi.mean(axis=0, keepdims=True)
        G = (Psi_c.T @ Psi_c) / Psi_c.shape[0]
        k = G.shape[0]
        off_diag = G - np.diag(np.diag(G))
        off_rms = float(np.sqrt(np.sum(off_diag ** 2) / max(1, k * (k - 1))))
        max_off = float(np.max(np.abs(off_diag))) if k > 1 else 0.0
        var_analytical = float(np.sum(self.coefs_ ** 2))
        var_empirical = float(np.var(self.predict_logits(X_eval)))
        return {
            "off_diag_rms": off_rms,
            "max_off_diag": max_off,
            "var_analytical": var_analytical,
            "var_empirical": var_empirical,
            "var_ratio_emp_to_ana": var_empirical / max(var_analytical, 1e-12),
        }
