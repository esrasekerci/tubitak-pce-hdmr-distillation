"""Dataset loaders for two real, domain-grounded UCI tabular classification benchmarks.

1. Default of Credit Card Clients (Yeh & Lien, 2009; UCI ML Repository / OpenML ID 42477):
   - n = 30,000 samples, d = 23 named financial features, binary classification (default).
   - High-stakes regulated finance with sharp repayment thresholds and temporal collinearity.

2. Human Activity Recognition (HAR) Using Smartphones (Anguita et al., 2013; UCI ID 240):
   - n = 10,299 samples, d = 561 named physical accelerometer/gyroscope features, 6 classes,
     plus 30 subject IDs enabling leak-free subject-disjoint cross-validation.
"""

from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import certifi
import numpy as np
import pandas as pd
import requests
from sklearn.datasets import fetch_openml

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CREDIT_FEATURE_NAMES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

HAR_UCI_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

HAR_CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


@dataclass(frozen=True)
class TabularDataset:
    """Standardized container for tabular classification datasets."""

    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    class_names: List[str]
    groups: Optional[np.ndarray] = None  # e.g., subject IDs for leak-free GroupKFold

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_classes(self) -> int:
        return int(len(self.class_names))


def load_credit_default(data_dir: Path = DATA_DIR) -> TabularDataset:
    """Load UCI Default of Credit Card Clients (n=30,000, d=23, binary)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "credit_default.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        bunch = fetch_openml(data_id=42477, as_frame=True, parser="liac-arff")
        X_df = bunch.data.copy()
        assert X_df.shape[1] == 23, f"Expected 23 features, got {X_df.shape[1]}"
        X_df.columns = CREDIT_FEATURE_NAMES
        y_raw = bunch.target.astype(str).str.strip()
        y_bin = y_raw.isin(["1", "1.0", "True"]).astype(int)
        df = X_df.astype(np.float64)
        df["target"] = y_bin.values
        df.to_csv(csv_path, index=False)

    X = df[CREDIT_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int64)
    return TabularDataset(
        name="credit_default",
        X=X,
        y=y,
        feature_names=list(CREDIT_FEATURE_NAMES),
        class_names=["NoDefault", "Default"],
        groups=None,
    )


def _deduplicate_names(names: List[str]) -> List[str]:
    """Ensure unique feature names (UCI HAR has duplicate bandsEnergy labels)."""
    seen: dict[str, int] = {}
    out: List[str] = []
    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1
        out.append(name if count == 0 else f"{name}__{count + 1}")
    return out


def load_har(data_dir: Path = DATA_DIR) -> TabularDataset:
    """Load UCI HAR Using Smartphones (n=10,299, d=561, 6 classes, 30 subjects)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    npz_path = data_dir / "uci_har.npz"
    meta_path = data_dir / "uci_har_features.txt"

    if npz_path.exists() and meta_path.exists():
        npz = np.load(npz_path)
        X = npz["X"]
        y = npz["y"]
        groups = npz["groups"]
        feature_names = [
            line.strip()
            for line in meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        resp = requests.get(HAR_UCI_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as outer_zf:
            inner_bytes = outer_zf.read("UCI HAR Dataset.zip")
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as zf:
            feat_lines = (
                zf.read("UCI HAR Dataset/features.txt").decode("utf-8").splitlines()
            )
            raw_names = [line.split()[1] for line in feat_lines if line.strip()]
            feature_names = _deduplicate_names(raw_names)

            X_tr = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/train/X_train.txt")))
            y_tr = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/train/y_train.txt")), dtype=np.int64) - 1
            g_tr = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/train/subject_train.txt")), dtype=np.int64)

            X_te = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/test/X_test.txt")))
            y_te = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/test/y_test.txt")), dtype=np.int64) - 1
            g_te = np.loadtxt(io.BytesIO(zf.read("UCI HAR Dataset/test/subject_test.txt")), dtype=np.int64)

        X = np.vstack([X_tr, X_te]).astype(np.float64)
        y = np.concatenate([y_tr, y_te]).astype(np.int64)
        groups = np.concatenate([g_tr, g_te]).astype(np.int64)
        np.savez_compressed(npz_path, X=X, y=y, groups=groups)
        meta_path.write_text("\n".join(feature_names) + "\n", encoding="utf-8")

    return TabularDataset(
        name="har",
        X=X,
        y=y,
        feature_names=feature_names,
        class_names=list(HAR_CLASS_NAMES),
        groups=groups,
    )


def get_dataset(name: str, data_dir: Path = DATA_DIR) -> TabularDataset:
    """Dispatch dataset loader by short name ('credit_default' or 'har')."""
    key = name.lower().strip()
    if key in {"credit", "credit_default"}:
        return load_credit_default(data_dir=data_dir)
    if key == "har":
        return load_har(data_dir=data_dir)
    raise ValueError(f"Unknown dataset '{name}'. Expected 'credit_default' or 'har'.")


if __name__ == "__main__":
    for ds_name in ("credit_default", "har"):
        ds = get_dataset(ds_name)
        corr = np.corrcoef(ds.X, rowvar=False)
        off_diag = np.abs(corr[np.triu_indices_from(corr, k=1)])
        class_counts = np.bincount(ds.y).tolist()
        n_groups = len(np.unique(ds.groups)) if ds.groups is not None else 0
        print(
            f"{ds.name.upper()}: shape={ds.X.shape}, classes={ds.n_classes} {class_counts}, "
            f"groups={n_groups}, nan={np.isnan(ds.X).sum()}, "
            f"median|r|={np.median(off_diag):.3f}, max|r|={np.max(off_diag):.3f}, "
            f"frac(|r|>0.7)={(off_diag > 0.7).mean():.3f}"
        )
        print(f"  sample features: {ds.feature_names[:8]}")
