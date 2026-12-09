"""Centralized configuration for IEEE Q1 5-fold CV distillation experiments.

Benchmarks:
  1. Credit Default (Yeh & Lien, 2009; UCI/OpenML 42477): n=30,000, d=23, binary,
     5-fold StratifiedKFold.
  2. UCI HAR Smartphones (Anguita et al., 2013; UCI 240): n=10,299, d=561, 6-class,
     30 subjects, 5-fold subject-disjoint GroupKFold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
REPORT_FIG_DIR = ROOT_DIR / "report" / "figures"


@dataclass(frozen=True)
class DatasetExperimentConfig:
    """Dataset-specific sweep and reference operating-point configuration."""

    name: str
    ebm_interactions: int
    ebm_max_bins: int
    ebm_outer_bags: int
    ebm_max_rounds: int
    ebm_term_ks: Tuple[int, ...]
    pce_ks: Tuple[int, ...]
    pce_max_degree_main: int
    pce_max_degree_inter: int
    pce_max_inter_features: int
    ref_ebm_k: int
    ref_pce_k: int
    top_ks: Tuple[int, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    """Global experimental protocol settings."""

    seed: int = 42
    n_folds: int = 5
    inner_val_fraction: float = 0.15
    pce_ridge_eps: float = 1e-6
    teacher_params: Dict[str, object] = field(
        default_factory=lambda: {
            "n_estimators": 600,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "n_jobs": 4,
            "verbose": -1,
        }
    )
    datasets: Dict[str, DatasetExperimentConfig] = field(
        default_factory=lambda: {
            "credit_default": DatasetExperimentConfig(
                name="credit_default",
                ebm_interactions=25,
                ebm_max_bins=128,
                ebm_outer_bags=8,
                ebm_max_rounds=2500,
                ebm_term_ks=(4, 8, 12, 16, 23, 32, 48),
                pce_ks=(4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192),
                pce_max_degree_main=4,
                pce_max_degree_inter=3,
                pce_max_inter_features=23,
                ref_ebm_k=32,
                ref_pce_k=32,
                top_ks=(3, 5, 10),
            ),
            "har": DatasetExperimentConfig(
                name="har",
                ebm_interactions=20,
                ebm_max_bins=64,
                ebm_outer_bags=4,
                ebm_max_rounds=1500,
                ebm_term_ks=(10, 20, 40, 80, 120, 200, 350, 581),
                pce_ks=(10, 20, 40, 80, 120, 200, 300),
                pce_max_degree_main=3,
                pce_max_degree_inter=2,
                pce_max_inter_features=40,
                ref_ebm_k=80,
                ref_pce_k=80,
                top_ks=(10, 20, 50),
            ),
        }
    )


DEFAULT_CONFIG = ExperimentConfig()
