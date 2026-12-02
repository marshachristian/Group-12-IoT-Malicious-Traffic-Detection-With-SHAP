"""SHAP explanations for the Decision Tree classifier.

Method: shap.TreeExplainer, feature_perturbation="tree_path_dependent".
  * Exact for a single tree and needs no background dataset.
  * Explains P(attack) = predict_proba[:, 1]. For sklearn trees the raw
    tree output already is the class probability, so SHAP values add up to it.

Run:  python -m shap_analysis.dt_shap            (writes to outputs/dt/)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from shap_analysis.data import REPO_ROOT, load_split
from shap_analysis.models import make_decision_tree

ATTACK = 1
DEFAULT_OUT = REPO_ROOT / "outputs" / "dt"
BEESWARM_SAMPLE = 5000  # beeswarm only; global numbers use every test row


def explain(model, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values for the attack class, shape (n_rows, n_features)."""
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    exp = explainer(X)
    # SHAP >=0.45 returns (n, f, n_classes); older versions returned a list per class.
    if exp.values.ndim == 3:
        exp = exp[:, :, ATTACK]
    return exp


def pick_examples(model, X: pd.DataFrame, y: pd.Series) -> dict[str, int]:
    """Positional indices of one TP, TN, FP, FN.

    Correct cases: the most confident one. Mistakes: the most confidently wrong one,
    since those are the most informative to explain.
    """
    p = model.predict_proba(X)[:, ATTACK]
    pred = (p >= 0.5).astype(int)
    y = y.to_numpy()
    out = {}
    for name, truth, guess in [("true_positive", 1, 1), ("true_negative", 0, 0),
                               ("false_positive", 0, 1), ("false_negative", 1, 0)]:
        idx = np.flatnonzero((y == truth) & (pred == guess))
        if len(idx) == 0:
            continue
        confidence = p[idx] if guess == 1 else 1 - p[idx]
        out[name] = int(idx[np.argmax(confidence)])
    return out


def global_importance(exp: shap.Explanation, model) -> pd.DataFrame:
    """Mean |SHAP| per feature next to the tree's built-in Gini importance."""
    mean_abs = np.abs(exp.values).mean(axis=0)
    df = pd.DataFrame({
        "feature": exp.feature_names,
        "mean_abs_shap": mean_abs,
        "mean_abs_shap_share": mean_abs / mean_abs.sum(),
        "gini_importance": model.feature_importances_,
    })
    df["shap_rank"] = df["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    df["gini_rank"] = df["gini_importance"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def _save(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def make_plots(exp, model, X, y, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []

    shap.plots.bar(exp, max_display=10, show=False)
    plt.title("Decision Tree: mean |SHAP| (P(attack)), all test rows")
    written.append(out / "bar_mean_abs_shap.png"); _save(written[-1])

    rng = np.random.default_rng(100)
    sample = rng.choice(len(exp.values), size=min(BEESWARM_SAMPLE, len(exp.values)), replace=False)
    shap.plots.beeswarm(exp[sample], max_display=10, show=False)
    plt.title(f"Decision Tree: SHAP beeswarm ({len(sample)} test rows)")
    written.append(out / "beeswarm.png"); _save(written[-1])

    imp = global_importance(exp, model)
    fig, ax = plt.subplots(figsize=(8, 5))
    ypos = np.arange(len(imp))
    ax.barh(ypos - 0.2, imp["mean_abs_shap_share"], height=0.4, label="mean |SHAP| (share)")
    ax.barh(ypos + 0.2, imp["gini_importance"], height=0.4, label="Gini importance")
    ax.set_yticks(ypos, imp["feature"]); ax.invert_yaxis()
    ax.set_xlabel("share of total importance"); ax.legend()
    ax.set_title("Decision Tree: SHAP vs built-in Gini importance")
    written.append(out / "shap_vs_gini.png"); _save(written[-1])

    for name, i in pick_examples(model, X, y).items():
        shap.plots.waterfall(exp[i], max_display=10, show=False)
        plt.title(f"{name.replace('_', ' ')} (test row {i}, true label {int(y.iloc[i])})")
        written.append(out / f"waterfall_{name}.png"); _save(written[-1])
    return written


def run(out: Path = DEFAULT_OUT) -> dict:
    split = load_split()
    model = make_decision_tree().fit(split.X_train, split.y_train)
    exp = explain(model, split.X_test)

    proba = model.predict_proba(split.X_test)[:, ATTACK]
    max_err = float(np.max(np.abs(exp.values.sum(axis=1) + exp.base_values - proba)))

    out.mkdir(parents=True, exist_ok=True)
    imp = global_importance(exp, model)
    imp.to_csv(out / "global_importance.csv", index=False)

    examples = pick_examples(model, split.X_test, split.y_test)
    rows = []
    for name, i in examples.items():
        row = {"case": name, "test_row": i, "true_label": int(split.y_test.iloc[i]),
               "p_attack": float(proba[i]), "base_value": float(exp.base_values[i])}
        row.update({f"shap[{f}]": float(v) for f, v in zip(exp.feature_names, exp.values[i])})
        row.update({f"value[{f}]": float(v) for f, v in zip(exp.feature_names, split.X_test.iloc[i])})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "example_explanations.csv", index=False)

    plots = make_plots(exp, model, split.X_test, split.y_test, out)
    return {"additivity_max_error": max_err, "importance": imp, "examples": examples, "plots": plots}


def main():
    plt.switch_backend("Agg")  # CLI writes files only; notebooks keep inline plots
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    res = run(ap.parse_args().out)
    print(f"additivity max error: {res['additivity_max_error']:.2e}")
    print(res["importance"].to_string(index=False))
    print("examples:", res["examples"])
    print("plots:", *[str(p) for p in res["plots"]], sep="\n  ")


if __name__ == "__main__":
    main()
