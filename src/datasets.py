"""Dataset loaders for UCI MAGIC Gamma Telescope and UCI Musk (Version 2).

Both datasets are real tabular binary classification benchmarks from the
UCI Machine Learning Repository (fetched via OpenML with local caching):
1. MAGIC Gamma Telescope: 19,020 samples, 10 continuous features (moderate-dim).
2. Musk (Version 2): 6,598 samples, 166 continuous features (high-dim).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import certifi
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

os.environ.setdefault("SSL_CERT_FILE", certifi.where())


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_magic(data_dir: Path = DATA_DIR) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the UCI MAGIC Gamma Telescope dataset (n=19,020, d=10, binary)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "magic_gamma.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        bunch = fetch_openml(data_id=1120, as_frame=True, parser="auto")
        X_df = bunch.data.copy()
        y_raw = bunch.target.astype(str).str.strip()
        # Positive class 'g' (gamma signal) = 1, 'h' (hadron background) = 0
        y_bin = (y_raw == "g").astype(int)
        df = X_df.copy()
        df["target"] = y_bin.values
        df.to_csv(csv_path, index=False)

    feature_names = [c.rstrip(":") for c in df.columns if c != "target"]
    X = df[[c for c in df.columns if c != "target"]].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int64)
    return X, y, feature_names


def load_musk(data_dir: Path = DATA_DIR) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the UCI Musk (Version 2) dataset (n=6,598, d=166, binary)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "musk_v2.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        bunch = fetch_openml(data_id=1116, as_frame=True, parser="liac-arff")
        X_df = bunch.data.copy()
        # Drop non-feature identifier columns if present (molecule_name, conformation_name)
        drop_cols = [
            c
            for c in X_df.columns
            if not pd.api.types.is_numeric_dtype(X_df[c])
            or c.lower() in {"id", "molecule_name", "conformation_name"}
        ]
        X_df = X_df.drop(columns=drop_cols)
        y_raw = bunch.target.astype(str).str.strip()
        y_bin = (y_raw.isin(["1", "1.0", "musk", "True"])).astype(int)
        df = X_df.copy()
        df["target"] = y_bin.values
        df.to_csv(csv_path, index=False)

    feature_names = [c for c in df.columns if c != "target"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int64)
    return X, y, feature_names


def get_dataset(name: str, data_dir: Path = DATA_DIR) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Dispatch dataset loader by short name ('magic' or 'musk')."""
    key = name.lower().strip()
    if key == "magic":
        return load_magic(data_dir=data_dir)
    if key == "musk":
        return load_musk(data_dir=data_dir)
    raise ValueError(f"Unknown dataset '{name}'. Expected 'magic' or 'musk'.")


if __name__ == "__main__":
    for ds_name in ("magic", "musk"):
        X, y, feats = get_dataset(ds_name)
        corr = np.corrcoef(X, rowvar=False)
        off_diag = np.abs(corr[np.triu_indices_from(corr, k=1)])
        print(
            f"{ds_name.upper()}: shape={X.shape}, pos_rate={y.mean():.3f}, "
            f"nan={np.isnan(X).sum()}, median|r|={np.median(off_diag):.3f}, "
            f"max|r|={np.max(off_diag):.3f}, frac(|r|>0.7)={(off_diag > 0.7).mean():.3f}"
        )
        print(f"  first 10 features: {feats[:10]}")
