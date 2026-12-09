"""Mathematical verification tests for PCE-HDMR Sobol' indices and analytical LOO."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from students import DistilledSparsePCEHDMR, eval_orthonormal_legendre


class TestPCEHDMRVerification(unittest.TestCase):
    """Verify core mathematical properties of DistilledSparsePCEHDMR."""

    def test_legendre_orthonormality(self) -> None:
        """Verify E[P_tilde_k(U) P_tilde_l(U)] = delta_{kl} on Uniform[-1, 1]."""
        rng = np.random.default_rng(0)
        u = rng.uniform(-1.0, 1.0, size=(200_000, 1))
        leg = eval_orthonormal_legendre(u, degree=5)[:, :, 0]  # (5, n)
        gram = (leg @ leg.T) / u.shape[0]
        np.testing.assert_allclose(gram, np.eye(5), atol=0.015)

    def test_ishigami_analytical_sobol_indices(self) -> None:
        """Verify analytical Sobol' indices against closed-form Ishigami ground truth.

        Ishigami function (a=7, b=0.1) on [-pi, pi]^3:
          f(x) = sin(x1) + 7 * sin^2(x2) + 0.1 * x3^4 * sin(x1)
        Exact theoretical Sobol' indices (Sudret, 2008):
          S1 = [0.3139, 0.4424, 0.0000]
          ST = [0.5576, 0.4424, 0.2437]
        """
        rng = np.random.default_rng(42)
        n = 4000
        u = rng.uniform(-1.0, 1.0, size=(n, 3))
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

        expected_s1 = np.array([0.3139, 0.4424, 0.0000])
        expected_st = np.array([0.5576, 0.4424, 0.2437])
        np.testing.assert_allclose(sobol["S1"], expected_s1, atol=0.015)
        np.testing.assert_allclose(sobol["ST"], expected_st, atol=0.015)
        self.assertGreater(pce.loo_q2_, 0.995)

    def test_analytical_loo_matches_bruteforce(self) -> None:
        """Verify hat-matrix analytical LOO MSE matches brute-force LOO refitting."""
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

        # Brute-force LOO on the exact same active basis columns
        assert pce._Psi_train_cache_ is not None
        Psi_act = pce._Psi_train_cache_[:, pce.active_indices_]
        X_aug = np.column_stack([np.ones(n), Psi_act])
        bf_sq_errs = []
        for i in range(n):
            mask = np.arange(n) != i
            theta_i, *_ = np.linalg.lstsq(X_aug[mask], y[mask], rcond=None)
            bf_sq_errs.append((y[i] - X_aug[i] @ theta_i) ** 2)
        bf_loo_mse = float(np.mean(bf_sq_errs))
        self.assertAlmostEqual(pce.loo_mse_, bf_loo_mse, places=8)


if __name__ == "__main__":
    unittest.main()
