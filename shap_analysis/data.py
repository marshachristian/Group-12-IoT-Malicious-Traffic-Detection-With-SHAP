"""Shared data pipeline for the SHAP work.

Reproduces the preprocessing in `Code/FeaturesSelection & Classification.ipynb`
exactly, so every teammate explains the same models on the same split.

Differences from the notebook are mechanical only:
  * reads the CSVs from the repo's ICUDatasetProcessed/ folder (same folder the
    shared notebook uses), falling back to ICU_Dataset/ICUDatasetProcessed.zip
  * reads the files in a fixed order (see CSV_ORDER)
  * uses pd.concat (DataFrame.append was removed in pandas 2.0)
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "ICUDatasetProcessed"
DEFAULT_ZIP = REPO_ROOT / "ICU_Dataset" / "ICUDatasetProcessed.zip"

# Order matters: train_test_split depends on row order. The notebook originally used
# unsorted os.listdir(), which differs between operating systems; this is the order the
# paper's numbers come from (and what sorted() gives).
CSV_ORDER = ("Attack.csv", "environmentMonitoring.csv", "patientMonitoring.csv")

# Feature set "fs2" from the notebook (the one the models were trained on).
FEATURES = [
    "frame.time_delta",
    "tcp.time_delta",
    "tcp.flags.ack",
    "tcp.flags.push",
    "tcp.flags.reset",
    "mqtt.hdrflags",
    "mqtt.msgtype",
    "mqtt.qos",
    "mqtt.retain",
    "mqtt.ver",
]
LABEL = "label"
TEST_SIZE = 0.3
RANDOM_STATE = 100


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def _read_csv(source) -> pd.DataFrame:
    return pd.read_csv(source, low_memory=False).fillna(0)


def load_raw(source: Path | str | None = None) -> pd.DataFrame:
    """Read and concatenate the three processed CSVs, NaN -> 0 per file.

    `source` may be a folder holding the CSVs or the zip. Default: the repo's
    ICUDatasetProcessed/ folder, else the zip.
    """
    if source is None:
        source = DEFAULT_DIR if DEFAULT_DIR.is_dir() else DEFAULT_ZIP
    source = Path(source)
    if source.is_dir():
        frames = [_read_csv(source / name) for name in CSV_ORDER]
    else:
        with zipfile.ZipFile(source) as z:
            frames = []
            for name in CSV_ORDER:
                with z.open(f"ICUDatasetProcessed/{name}") as f:
                    frames.append(_read_csv(f))
    return pd.concat(frames, ignore_index=True)


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Select fs2 + label and label-encode mqtt.hdrflags, as in the notebook."""
    df = raw[FEATURES + [LABEL]].copy()
    df["mqtt.hdrflags"] = LabelEncoder().fit_transform(df["mqtt.hdrflags"].astype(str))
    return df


def load_split(source: Path | str | None = None) -> Split:
    df = preprocess(load_raw(source))
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=[LABEL]), df[LABEL], test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return Split(X_train, X_test, y_train, y_test)
