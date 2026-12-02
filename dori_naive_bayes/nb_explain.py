"""
Helper functions for reproducing the Gaussian Naive Bayes baseline and computing
SHAP explanations for:
Hussain et al., "A Framework for Malicious Traffic Detection in IoT Healthcare
Environment" (Sensors, 2021).
Original repo: https://github.com/ThingzDefense/Malicious-Traffic-Detection-in-IoT-Healthcare-Environment

Author: Dori Almanza (CS 4371, Fall 2026)
Written with help from Claude (Opus 5.5); verification is logged in AI_AUDIT.

The data and 70/30 split come from the team's shared loader
(shap_analysis/data.py), which rebuilds the split from the authors' notebook
(FeaturesSelection & Classification.ipynb), so every teammate explains models
trained on the same data. This file trains Naive Bayes on that split, checks it
against the paper's Table 3, then calculates exact SHAP values for the test set.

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

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB

# The team's shared data loader (repo root must be on sys.path; the notebook's
# first cell does this). It reads ICUDatasetProcessed/ from the repo.
from shap_analysis.data import FEATURES, LABEL, load_split  # noqa: F401

# --------------------------------------------------------------------------
# Numbers printed in the authors' notebook; used to prove we reproduced them
# --------------------------------------------------------------------------

EXPECTED_ROWS = 188_694
EXPECTED_LABEL_COUNTS = {0: 108_568, 1: 80_126}
PAPER_NB_CONFUSION = np.array([[32_583, 37],
                               [11_471, 12_518]])


# --------------------------------------------------------------------------
# 1. Model and metrics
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
# 2. Exact explanations for Gaussian Naive Bayes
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
# 3. Demo helper: explain one packet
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
