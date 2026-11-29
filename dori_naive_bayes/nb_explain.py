"""
Helper functions for reproducing the Gaussian Naive Bayes baseline and computing
SHAP explanations for:
Hussain et al., "A Framework for Malicious Traffic Detection in IoT Healthcare
Environment" (Sensors, 2021).
Original repo: https://github.com/ThingzDefense/Malicious-Traffic-Detection-in-IoT-Healthcare-Environment

Author: Dori Almanza (CS 4371, Fall 2026)
Written with help from Claude (Opus 5.5); verification is logged in AI_AUDIT.

This script rebuilds the dataset and 70/30 split from the authors' notebook
(FeaturesSelection & Classification.ipynb) to match their Table 3 Naive Bayes results,
then calculates exact SHAP values for the test set.

Because Gaussian Naive Bayes assumes feature independence given the class, the
log-odds for an attack is just a sum of individual feature terms:

    log P(attack|x) - log P(normal|x) = log(prior_attack / prior_normal) + sum_j g_j(x_j)

where:
    g_j(x_j) = log N(x_j | mean_attack_j, var_attack_j) - log N(x_j | mean_normal_j, var_normal_j)

Since the model is purely additive across features, the exact SHAP value for
feature j (relative to a background dataset B) simplifies to:

    phi_j(x) = g_j(x_j) - E_{b in B}[g_j(b_j)]

This lets us compute exact SHAP values across all ~56,000 test packets almost
instantly instead of relying on slow approximations (though we still use
shap.KernelExplainer on a subset to double-check the math).
"""

from __future__ import annotations

import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------------------------------
# Constants copied from the authors' notebook / paper
# --------------------------------------------------------------------------

# The 10 features the authors selected with L1 Logistic Regression (paper 3.5.2)
FEATURES = [
    "frame.time_delta", "tcp.time_delta", "tcp.flags.ack", "tcp.flags.push",
    "tcp.flags.reset", "mqtt.hdrflags", "mqtt.msgtype", "mqtt.qos",
    "mqtt.retain", "mqtt.ver",
]
LABEL = "label"  # 0 = normal, 1 = attack

# The three processed CSVs inside ICUDatasetProcessed.zip
CSV_FILES = ["Attack.csv", "environmentMonitoring.csv", "patientMonitoring.csv"]

# Numbers printed in the authors' notebook; used to prove we reproduced them
EXPECTED_ROWS = 188_694
EXPECTED_LABEL_COUNTS = {0: 108_568, 1: 80_126}
PAPER_NB_CONFUSION = np.array([[32_583, 37],
                               [11_471, 12_518]])

SPLIT_TEST_SIZE = 0.3
SPLIT_RANDOM_STATE = 100

# Where to download the data if it is not already in the repository
AUTHORS_REPO = ("https://github.com/ThingzDefense/"
                "Malicious-Traffic-Detection-in-IoT-Healthcare-Environment")
ZIP_URLS = [f"{AUTHORS_REPO}/raw/{branch}/ICUDatasetProcessed.zip"
            for branch in ("main", "master")]


# --------------------------------------------------------------------------
# 1. Getting the data
# --------------------------------------------------------------------------

def _has_csvs(folder: str) -> bool:
    """True if `folder` directly contains all three dataset CSVs."""
    return all(os.path.isfile(os.path.join(folder, f)) for f in CSV_FILES)


def _folder_with_csvs(root: str) -> str | None:
    """Look in `root` and its immediate subfolders (one level only).

    The search is deliberately shallow: an earlier recursive version scanned
    the whole disk in Colab (where '..' is the system root) and hung.
    """
    if not os.path.isdir(root):
        return None
    if _has_csvs(root):
        return root
    for name in sorted(os.listdir(root)):
        sub = os.path.join(root, name)
        if os.path.isdir(sub) and _has_csvs(sub):
            return sub
    return None


def find_data(search_roots=(".", "data", "..", os.path.join("..", "data")),
              extract_to="data",
              allow_download=True) -> str:
    """Locate the ICU dataset CSVs, unzipping or downloading them if needed.

    Search order:
      1. $ICU_DATA_DIR, if set
      2. already-extracted CSVs in any of `search_roots` (one level deep)
      3. ICUDatasetProcessed.zip in any of `search_roots` (gets unzipped)
      4. download the zip from the authors' GitHub repository
    Returns the folder that contains the three CSV files.
    """
    env_dir = os.environ.get("ICU_DATA_DIR")
    if env_dir and (found := _folder_with_csvs(env_dir)):
        return found

    for root in search_roots:
        if found := _folder_with_csvs(root):
            return found

    os.makedirs(extract_to, exist_ok=True)
    for root in search_roots:
        zip_path = os.path.join(root, "ICUDatasetProcessed.zip")
        if os.path.isfile(zip_path):
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_to)
            return _folder_with_csvs(extract_to)

    if not allow_download:
        raise FileNotFoundError("ICUDatasetProcessed.zip not found.")

    zip_path = os.path.join(extract_to, "ICUDatasetProcessed.zip")
    for url in ZIP_URLS:
        try:
            print(f"Downloading dataset from {url} ...")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_to)
            return _folder_with_csvs(extract_to)
        except Exception as err:  # try the next branch name
            print(f"  failed: {err}")
    raise FileNotFoundError(
        "Could not find or download ICUDatasetProcessed.zip. Download it "
        f"manually from {AUTHORS_REPO} and put it next to this notebook.")


# --------------------------------------------------------------------------
# 2. Rebuilding the authors' dataset and split
# --------------------------------------------------------------------------

def load_dataset(folder: str) -> pd.DataFrame:
    """Load and merge the three CSVs the same way the authors' notebook did.

    Changes from the original code (behaviour is the same):
      * `DataFrame.append` was removed in pandas 2.0 -> we use `pd.concat`.
      * Files are read in a fixed order (the authors relied on os.listdir,
        which printed Attack, environmentMonitoring, patientMonitoring).
      * Text columns are cast to `object` before fillna(0) so this also works
        with pandas 3's strict string dtype.
    """
    frames = []
    for name in CSV_FILES:  # same order as in the authors' notebook output
        df = pd.read_csv(os.path.join(folder, name), low_memory=False)
        text_cols = df.select_dtypes(exclude="number").columns
        df[text_cols] = df[text_cols].astype(object)
        df = df.fillna(0)  # authors replaced missing values with 0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def encode_hdrflags(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode mqtt.hdrflags (hex text such as '0x30') like the authors."""
    df = df.copy()
    encoder = LabelEncoder()
    try:
        df["mqtt.hdrflags"] = encoder.fit_transform(df["mqtt.hdrflags"])
    except TypeError:
        # Column mixes numbers (the filled-in 0s) and text; compare as text.
        df["mqtt.hdrflags"] = encoder.fit_transform(df["mqtt.hdrflags"].astype(str))
    return df


def prepare_split(df: pd.DataFrame):
    """Keep the 10 selected features and make the authors' 70/30 split."""
    data = encode_hdrflags(df[FEATURES + [LABEL]])
    X = data[FEATURES].astype(float)
    y = data[LABEL].astype(int)
    return train_test_split(X, y, test_size=SPLIT_TEST_SIZE,
                            random_state=SPLIT_RANDOM_STATE)


# --------------------------------------------------------------------------
# 3. Model and metrics
# --------------------------------------------------------------------------

def train_naive_bayes(X_train, y_train) -> GaussianNB:
    """Same model as the paper: GaussianNB with default settings."""
    return GaussianNB().fit(X_train, y_train)


def metrics_by_hand(cm: np.ndarray) -> dict:
    """Compute the four paper metrics from a confusion matrix by hand.

    sklearn layout: [[TN, FP],
                     [FN, TP]]   (rows = true label, columns = prediction)
    NOTE: the paper's Equation (2) writes recall as TN/(TN+FN); the standard
    definition (and what sklearn and the authors' code compute) is TP/(TP+FN).
    """
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "accuracy": 100 * (tp + tn) / cm.sum(),
        "precision": 100 * precision,
        "recall": 100 * recall,
        "f1": 100 * 2 * precision * recall / (precision + recall),
    }


def metrics_sklearn(y_true, y_pred) -> dict:
    """Same four metrics using sklearn, to cross-check metrics_by_hand."""
    return {
        "accuracy": 100 * accuracy_score(y_true, y_pred),
        "precision": 100 * precision_score(y_true, y_pred),
        "recall": 100 * recall_score(y_true, y_pred),
        "f1": 100 * f1_score(y_true, y_pred),
    }


# --------------------------------------------------------------------------
# 4. Exact explanations for Gaussian Naive Bayes
# --------------------------------------------------------------------------

def _class_variances(model: GaussianNB) -> np.ndarray:
    """Per-class feature variances (`sigma_` was renamed `var_` in sklearn 1.0)."""
    return model.var_ if hasattr(model, "var_") else model.sigma_


def per_feature_log_odds(model: GaussianNB, X) -> np.ndarray:
    """g_j(x_j): how much each feature value pushes toward 'attack'.

    Returns an array of shape (n_rows, n_features). Positive = looks like an
    attack, negative = looks normal.
    """
    X = np.asarray(X, dtype=float)
    mean, var = model.theta_, _class_variances(model)

    def log_gauss(c):  # log N(x | mean_c, var_c), element-wise
        return -0.5 * np.log(2 * np.pi * var[c]) - 0.5 * (X - mean[c]) ** 2 / var[c]

    return log_gauss(1) - log_gauss(0)


def log_odds(model: GaussianNB, X) -> np.ndarray:
    """Model log-odds of 'attack', computed from sklearn's own probabilities."""
    X = np.asarray(X, dtype=float)
    names = getattr(model, "feature_names_in_", None)
    if names is not None:  # keep column names so sklearn doesn't warn
        X = pd.DataFrame(X, columns=names)
    log_p = model.predict_log_proba(X)
    return log_p[:, 1] - log_p[:, 0]


def nb_shap_values(model: GaussianNB, X, background):
    """Exact SHAP values (in log-odds units) for Gaussian Naive Bayes.

    Returns (phi, base_value):
      phi        : array (n_rows, n_features), one contribution per feature
      base_value : the model's average log-odds over the background sample
    For every row:  base_value + phi.sum() == log_odds(model, row)
    """
    g_x = per_feature_log_odds(model, X)
    g_bg = per_feature_log_odds(model, background).mean(axis=0)
    phi = g_x - g_bg
    base_value = float(np.log(model.class_prior_[1] / model.class_prior_[0])
                       + g_bg.sum())
    return phi, base_value


def check_additivity(model, X, phi, base_value, tol=1e-6) -> float:
    """SHAP sanity check from our proposal: base + sum(SHAP) == model output.

    Returns the largest absolute error; raises if it is larger than `tol`
    (relative to the size of the log-odds).
    """
    target = log_odds(model, X)
    err = np.abs(base_value + phi.sum(axis=1) - target)
    rel = err / np.maximum(1.0, np.abs(target))
    if rel.max() > tol:
        raise AssertionError(f"Additivity check failed: max error {err.max():.3g}")
    return float(err.max())


# --------------------------------------------------------------------------
# 5. Demo helper: explain one packet
# --------------------------------------------------------------------------

def explain_packet(model, x_row: pd.Series, background, true_label=None,
                   top_k=5) -> dict:
    """Prediction, confidence and top contributing features for one packet."""
    X_one = x_row.to_frame().T.astype(float)
    proba_attack = float(model.predict_proba(X_one)[0, 1])
    phi, base = nb_shap_values(model, X_one, background)
    contrib = pd.Series(phi[0], index=X_one.columns)
    order = contrib.abs().sort_values(ascending=False).index[:top_k]
    return {
        "prediction": "attack" if proba_attack >= 0.5 else "normal",
        "confidence": max(proba_attack, 1 - proba_attack),
        "true_label": None if true_label is None else ("attack" if true_label else "normal"),
        "base_log_odds": base,
        "log_odds": base + contrib.sum(),
        "top_features": [(f, float(x_row[f]), float(contrib[f])) for f in order],
    }


def print_explanation(result: dict) -> None:
    """Pretty-print the output of explain_packet for the live demo."""
    print(f"Prediction : {result['prediction'].upper()}"
          f"   (confidence {100 * result['confidence']:.2f}%)")
    if result["true_label"] is not None:
        verdict = "CORRECT" if result["true_label"] == result["prediction"] else "WRONG"
        print(f"True label : {result['true_label']}  -> {verdict}")
    print(f"Log-odds   : base {result['base_log_odds']:+.2f}  ->  "
          f"final {result['log_odds']:+.2f}   (positive = attack)")
    print("Top features (value, push toward attack(+) / normal(-)):")
    for name, value, push in result["top_features"]:
        print(f"  {name:<18} = {value:<12.6g} {push:+10.2f}")
