"""Centralized configuration for reproducible 5-fold CV distillation experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
REPORT_FIG_DIR = ROOT_DIR / "report" / "figures"


@dataclass(frozen=True)
class DatasetExperimentConfig:
    """Dataset-specific sweep and reference operating-point configuration."""

    name: str
    openml_id: int
    tree_depths: Tuple[int, ...]
    pce_ks: Tuple[int, ...]
    pce_max_degree_main: int
    pce_max_degree_inter: int
    pce_max_inter_features: int
    ref_tree_depth: int
    ref_pce_k: int
    top_ks: Tuple[int, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    """Global experimental protocol settings."""

    seed: int = 42
    n_folds: int = 5
    inner_val_fraction: float = 0.15
    n_bootstrap: int = 1000
    tree_min_samples_leaf: int = 10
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
            "magic": DatasetExperimentConfig(
                name="magic",
                openml_id=1120,
                tree_depths=(2, 3, 4, 5, 6, 7, 8, 10, 12, 15),
                pce_ks=(4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 240),
                pce_max_degree_main=5,
                pce_max_degree_inter=4,
                pce_max_inter_features=10,
                ref_tree_depth=5,
                ref_pce_k=32,
                top_ks=(3, 5),
            ),
            "musk": DatasetExperimentConfig(
                name="musk",
                openml_id=1116,
                tree_depths=(2, 3, 4, 5, 6, 7, 8, 10, 12, 15),
                pce_ks=(5, 10, 20, 40, 60, 80, 120, 160, 220, 300, 360),
                pce_max_degree_main=3,
                pce_max_degree_inter=2,
                pce_max_inter_features=40,
                ref_tree_depth=6,
                ref_pce_k=80,
                top_ks=(5, 10, 20),
            ),
        }
    )


DEFAULT_CONFIG = ExperimentConfig()
