"""Mathematical verification tests for PCE-HDMR (Sobol', LOO) and Distilled EBM."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from students import (
    DistilledEBMGA2M,
    DistilledSparsePCEHDMR,
    EmpiricalOrthonormalBasis,
    eval_orthonormal_legendre,
)


class TestStudentsVerification(unittest.TestCase):
    """Verify mathematical correctness of PCE-HDMR and EBM students."""

    def test_legendre_orthonormality(self) -> None:
        rng = np.random.default_rng(0)
        u = rng.uniform(-1.0, 1.0, size=(200_000, 1))
        leg = eval_orthonormal_legendre(u, degree=5)[:, :, 0]
        gram = (leg @ leg.T) / u.shape[0]
        np.testing.assert_allclose(gram, np.eye(5), atol=0.015)

    def test_ishigami_analytical_sobol_indices(self) -> None:
        """Exact closed-form Ishigami Sobol' indices (Sudret, 2008)."""
        rng = np.random.default_rng(42)
        u = rng.uniform(-1.0, 1.0, size=(4000, 3))
        x = np.pi * u
        y = np.sin(x[:, 0]) + 7.0 * np.sin(x[:, 1]) ** 2 + 0.1 * (x[:, 2] ** 4) * np.sin(x[:, 0])

        pce = DistilledSparsePCEHDMR(
            max_degree_main=8,
            max_degree_inter=9,
            max_inter_features=3,
            n_terms=45,
            ridge_eps=0.0,
            use_pit=False,
            random_state=42,
        )
        pce.fit_basis_and_path(u, y, max_path_terms=60)
        pce.refit_for_k(45)
        sobol = pce.analytical_sobol_indices()
        np.testing.assert_allclose(sobol["S1"], [0.3139, 0.4424, 0.0000], atol=0.015)
        np.testing.assert_allclose(sobol["ST"], [0.5576, 0.4424, 0.2437], atol=0.015)
        self.assertGreater(pce.loo_q2_, 0.995)

    def test_analytical_loo_matches_bruteforce(self) -> None:
        """Hat-matrix LOO MSE matches brute-force LOO refitting (Blatman & Sudret, 2011)."""
        rng = np.random.default_rng(7)
        n, d = 60, 3
        u = rng.uniform(-1.0, 1.0, size=(n, d))
        y = 1.5 * u[:, 0] - 0.8 * (u[:, 1] ** 2) + 0.6 * u[:, 0] * u[:, 2] + 0.1 * rng.normal(size=n)

        pce = DistilledSparsePCEHDMR(
            max_degree_main=3,
            max_degree_inter=2,
            max_inter_features=3,
            n_terms=6,
            ridge_eps=0.0,
            use_pit=False,
            random_state=7,
        )
        pce.fit_basis_and_path(u, y, max_path_terms=10)
        pce.refit_for_k(6)

        m0 = pce.models_[0]
        assert m0._Psi_train_cache_ is not None
        Psi_act = m0._Psi_train_cache_[:, m0.active_indices_]
        X_aug = np.column_stack([np.ones(n), Psi_act])
        bf_errs = []
        for i in range(n):
            mask = np.arange(n) != i
            theta_i, *_ = np.linalg.lstsq(X_aug[mask], y[mask], rcond=None)
            bf_errs.append((y[i] - X_aug[i] @ theta_i) ** 2)
        self.assertAlmostEqual(pce.loo_mse_, float(np.mean(bf_errs)), places=8)

    def test_ebm_additive_term_pruning_consistency(self) -> None:
        """Verify EBM full-term sum matches predict() and normalized importances sum to 1."""
        rng = np.random.default_rng(123)
        X = rng.normal(size=(400, 4))
        y = 2.0 * X[:, 0] - 1.5 * (X[:, 1] ** 2) + 0.8 * X[:, 0] * X[:, 2]
        ebm = DistilledEBMGA2M(interactions=3, max_bins=32, outer_bags=2, max_rounds=500, random_state=42)
        ebm.fit(X, y)
        pred_full = ebm.predict_logits(X)
        pred_all_terms = ebm.predict_logits(X, max_terms=ebm.n_total_terms())
        np.testing.assert_allclose(pred_full, pred_all_terms, atol=1e-6)
        imp = ebm.feature_importance()
        self.assertAlmostEqual(float(imp.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(imp)), 0)

    def test_apc_empirical_orthonormality_and_support_cap(self) -> None:
        """Verify data-driven aPC caps binary/discrete degree at m_j - 1 and is exact orthonormal."""
        rng = np.random.default_rng(11)
        n = 2000
        x_bin = rng.binomial(1, 0.35, size=n).astype(float)          # m=2 -> p=1
        x_ord = rng.choice([-1.0, 0.0, 2.0], size=n, p=[0.2, 0.5, 0.3])  # m=3 -> p=2
        x_skew = rng.lognormal(mean=0.0, sigma=0.8, size=n)          # continuous -> p=4
        X = np.column_stack([x_bin, x_ord, x_skew])

        apc = EmpiricalOrthonormalBasis(max_degree=4).fit(X)
        self.assertEqual(apc.feature_degrees_, [1, 2, 4])
        U = apc.transform_univariate(X)
        for j, pj in enumerate(apc.feature_degrees_):
            Phi_j = U[:pj, :, j].T  # (n, pj)
            np.testing.assert_allclose(Phi_j.mean(axis=0), np.zeros(pj), atol=1e-10)
            gram_j = (Phi_j.T @ Phi_j) / n
            np.testing.assert_allclose(gram_j, np.eye(pj), atol=1e-10)

    def test_exact_gram_structural_correlative_identity(self) -> None:
        """Verify Var_emp(z_hat) = c^T G c = D_diag + D_cov and sum(S_j^tot) = 1 (Li et al., 2010)."""
        rng = np.random.default_rng(29)
        n = 1000
        cov = np.array([[1.0, 0.85, 0.5], [0.85, 1.0, 0.6], [0.5, 0.6, 1.0]])
        X = rng.multivariate_normal(np.zeros(3), cov, size=n)
        y = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * (X[:, 2] ** 2) + 0.5 * X[:, 0] * X[:, 1]

        pce = DistilledSparsePCEHDMR(
            max_degree_main=3,
            max_degree_inter=2,
            max_inter_features=3,
            n_terms=8,
            ridge_eps=1e-6,
            basis_type="apc",
            random_state=29,
        )
        pce.fit_basis_and_path(X, y, max_path_terms=15)
        pce.refit_for_k(8)
        diag = pce.orthogonality_diagnostic(X)
        self.assertAlmostEqual(
            diag["var_empirical"],
            diag["var_diagonal"] + diag["var_correlative"],
            places=10,
        )
        sc = pce.structural_correlative_importance(X)
        self.assertAlmostEqual(float(np.sum(sc["S_tot"])), 1.0, places=10)
        self.assertAlmostEqual(float(np.sum(sc["S_a"] + sc["S_b"])), 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
