"""Mathematical verification tests for PCE-HDMR (Sobol', LOO) and Distilled EBM."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from students import DistilledEBMGA2M, DistilledSparsePCEHDMR, eval_orthonormal_legendre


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


if __name__ == "__main__":
    unittest.main()
