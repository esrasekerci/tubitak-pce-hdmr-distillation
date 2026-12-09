"""Interpretable student models for black-box knowledge distillation.

Implements two contrasting interpretable student families from the literature:
1. DistilledDecisionTree: Model extraction / tree distillation (Craven & Shavlik,
   1996; Bastani et al., 2017) that regresses teacher logits into a depth-bounded
   decision tree. Interpretability knob: max_depth (leaf count).
2. DistilledSparsePCEHDMR: Adaptive Sparse Polynomial Chaos Expansion in HDMR
   form (Rabitz & Alis, 1999; Sudret, 2008; Blatman & Sudret, 2011) using
   orthonormal Legendre polynomials on marginal PIT-transformed inputs and
   hybrid LARS-OLS selection. Interpretability knob: sparsity budget K (number
   of active polynomial basis terms). Global explanations are obtained
   analytically as first-order and total-order Sobol' sensitivity indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import eval_legendre, expit
from sklearn.linear_model import Ridge, lars_path
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeRegressor


def _eval_orthonormal_legendre(u: np.ndarray, degree: int) -> np.ndarray:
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
    """Decision tree student distilled from a frozen teacher's log-odds."""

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

    def fit(self, X: np.ndarray, teacher_logits: np.ndarray) -> "DistilledDecisionTree":
        self.n_features_ = X.shape[1]
        self.tree.fit(X, teacher_logits)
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
        """Number of leaf regions (decision rules)."""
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
    """Sparse Polynomial Chaos Expansion in HDMR form distilled from teacher logits.

    Uses marginal probability integral transforms (PIT) to map inputs to [-1, 1],
    constructs an orthonormal Legendre basis organized into 1st-order main effects
    and 2nd-order pairwise interactions, selects a sparse subset of K terms via
    Least Angle Regression (LARS), and refits active coefficients with OLS (or
    tiny ridge stabilization when collinearity is severe) following Blatman &
    Sudret (2011). Global explanations are computed analytically as first-order
    (S_i) and total-order (S_Ti) Sobol' sensitivity indices (Sudret, 2008).
    """

    def __init__(
        self,
        max_degree_main: int = 5,
        max_degree_inter: int = 4,
        max_inter_features: Optional[int] = None,
        n_terms: int = 40,
        ridge_eps: float = 1e-6,
        random_state: int = 42,
    ) -> None:
        self.max_degree_main = max_degree_main
        self.max_degree_inter = max_degree_inter
        self.max_inter_features = max_inter_features
        self.n_terms = n_terms
        self.ridge_eps = ridge_eps
        self.random_state = random_state

        self.n_features_: int = 0
        self.qt_: Optional[QuantileTransformer] = None
        self.candidate_terms_: List[PCEBasisTerm] = []
        self.lars_order_: List[int] = []
        self.active_indices_: np.ndarray = np.array([], dtype=int)
        self.intercept_: float = 0.0
        self.coefs_: np.ndarray = np.array([], dtype=np.float64)
        self._Psi_train_cache_: Optional[np.ndarray] = None
        self._y_train_cache_: Optional[np.ndarray] = None

    def _transform_to_uniform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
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
        # Map [0, 1] -> [-1, 1] with tiny epsilon away from boundary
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
        leg = _eval_orthonormal_legendre(u, max_deg)  # (max_deg, n, d)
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
        self, X: np.ndarray, teacher_logits: np.ndarray, max_path_terms: int = 300
    ) -> "DistilledSparsePCEHDMR":
        """Fit marginal PIT, build candidate HDMR-PCE basis, and compute LARS path.

        Computing the LARS ordering once allows fast, consistent evaluation
        across an entire sweep of sparsity budgets K via `refit_for_k(K)`.
        """
        self.n_features_ = X.shape[1]
        u = self._transform_to_uniform(X, fit=True)

        # Stage 1: Main-effect terms for all features
        main_terms = self._build_main_terms(self.n_features_)

        # Decide which features participate in pairwise interactions
        if self.max_inter_features is None or self.max_inter_features >= self.n_features_:
            inter_feats = list(range(self.n_features_))
        else:
            # Hierarchical heredity screening: select top features by main-effect correlation
            Psi_main = self._eval_design_matrix(u, main_terms)
            y_c = teacher_logits - teacher_logits.mean()
            # Ridge regression on main effects to score each feature's marginal contribution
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
        # Center columns and target for LARS selection
        Psi_mean = Psi.mean(axis=0, keepdims=True)
        Psi_c = Psi - Psi_mean
        y_mean = float(teacher_logits.mean())
        y_c = teacher_logits - y_mean

        # LARS path (exact Least Angle Regression, Blatman & Sudret 2011)
        max_iter = min(max_path_terms, Psi.shape[1], Psi.shape[0] - 2)
        _, active, _ = lars_path(
            Psi_c, y_c, method="lar", max_iter=max_iter, verbose=False
        )
        self.lars_order_ = [int(a) for a in active]
        self._Psi_train_cache_ = Psi
        self._y_train_cache_ = teacher_logits.copy()

        # Fit default K
        self.refit_for_k(self.n_terms)
        return self

    def refit_for_k(self, k: int) -> "DistilledSparsePCEHDMR":
        """Refit active coefficients for top-k LARS terms using OLS (tiny ridge)."""
        assert self._Psi_train_cache_ is not None and self._y_train_cache_ is not None
        k_eff = min(k, len(self.lars_order_))
        self.n_terms = k_eff
        self.active_indices_ = np.array(self.lars_order_[:k_eff], dtype=int)

        Psi_act = self._Psi_train_cache_[:, self.active_indices_]
        y = self._y_train_cache_

        # Hybrid LARS-OLS (tiny ridge_eps avoids singular matrices under severe collinearity)
        reg = Ridge(alpha=self.ridge_eps * Psi_act.shape[0], fit_intercept=True)
        reg.fit(Psi_act, y)
        self.intercept_ = float(reg.intercept_)
        self.coefs_ = np.asarray(reg.coef_, dtype=np.float64)
        return self

    def fit(self, X: np.ndarray, teacher_logits: np.ndarray) -> "DistilledSparsePCEHDMR":
        return self.fit_basis_and_path(
            X, teacher_logits, max_path_terms=max(self.n_terms + 10, 100)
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
        """Number of active non-zero polynomial terms K."""
        return int(len(self.active_indices_))

    def analytical_sobol_indices(self) -> Dict[str, np.ndarray]:
        """Compute analytical first-order (S1) and total-order (ST) Sobol' indices.

        Directly from the PCE coefficients under orthonormal basis (Sudret, 2008):
            D   = sum_{alpha != 0} c_alpha^2
            S1_j = (1/D) * sum_{alpha in A_j^main} c_alpha^2
            ST_j = (1/D) * sum_{alpha : alpha_j > 0} c_alpha^2
        """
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
        """Normalized analytical total-order Sobol' sensitivity indices."""
        return self.analytical_sobol_indices()["ST_norm"]

    def basis_summary(self) -> Dict[str, int]:
        """Count active main-effect vs interaction terms and unique features used."""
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
