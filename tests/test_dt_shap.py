"""Tests 2-7 for the Decision Tree SHAP explanations."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from shap_analysis.data import FEATURES
from shap_analysis.dt_shap import explain, global_importance, make_plots, pick_examples


@pytest.fixture(scope="module")
def exp(dt_model, split):
    return explain(dt_model, split.X_test)


def test_additivity_every_test_row(exp, dt_model, split):
    """Test 2: base value + sum of SHAP values == P(attack) for every row."""
    proba = dt_model.predict_proba(split.X_test)[:, 1]
    recon = exp.base_values + exp.values.sum(axis=1)
    np.testing.assert_allclose(recon, proba, atol=1e-6)


def test_shape_and_feature_alignment(exp, split):
    """Test 3: one value per (row, feature), in FEATURES order."""
    assert exp.values.shape == (len(split.X_test), len(FEATURES))
    assert list(exp.feature_names) == FEATURES


def test_unused_features_get_zero(exp, dt_model):
    """Test 4: a feature the tree never splits on gets exactly zero attribution."""
    unused = np.flatnonzero(dt_model.feature_importances_ == 0)
    assert np.all(exp.values[:, unused] == 0)
    used = np.flatnonzero(dt_model.feature_importances_ > 0)
    assert np.all(np.abs(exp.values[:, used]).sum(axis=0) > 0)


def test_toy_only_signal_feature_gets_credit():
    """Test 5: label = (A > 0.5); B is noise. All attribution must go to A."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"A": rng.random(2000), "B": rng.random(2000)})
    y = (X["A"] > 0.5).astype(int)
    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    e = explain(model, X)
    assert np.all(e.values[:, 1] == 0)
    assert np.all(np.sign(e.values[:, 0]) == np.where(y == 1, 1, -1))


def test_deterministic(dt_model, split):
    """Test 6: two runs give identical values."""
    X = split.X_test.iloc[:2000]
    np.testing.assert_array_equal(explain(dt_model, X).values, explain(dt_model, X).values)


def test_examples_cover_all_four_cases(dt_model, split):
    ex = pick_examples(dt_model, split.X_test, split.y_test)
    assert set(ex) == {"true_positive", "true_negative", "false_positive", "false_negative"}
    pred = dt_model.predict(split.X_test)
    y = split.y_test.to_numpy()
    assert y[ex["false_negative"]] == 1 and pred[ex["false_negative"]] == 0
    assert y[ex["false_positive"]] == 0 and pred[ex["false_positive"]] == 1


def test_global_importance_table(exp, dt_model):
    imp = global_importance(exp, dt_model)
    assert set(imp["feature"]) == set(FEATURES)
    assert np.isclose(imp["mean_abs_shap_share"].sum(), 1.0)


def test_plots_written(exp, dt_model, split, tmp_path):
    """Test 7: every plot file is created and non-empty."""
    paths = make_plots(exp, dt_model, split.X_test, split.y_test, tmp_path)
    names = {p.name for p in paths}
    assert {"bar_mean_abs_shap.png", "beeswarm.png", "shap_vs_gini.png"} <= names
    assert sum(n.startswith("waterfall_") for n in names) == 4
    assert all(p.stat().st_size > 10_000 for p in paths)


class _FixedProba:
    """Stub model returning fixed P(attack) so pick_examples is checkable by hand."""
    def __init__(self, p):
        self.p = np.asarray(p)

    def predict_proba(self, X):
        return np.column_stack([1 - self.p, self.p])


def test_pick_examples_chooses_most_confident():
    #           TN-ish  TN best  FP weak FP worst  FN weak FN worst  TP weak TP best
    p = [0.30, 0.01, 0.60, 0.95, 0.40, 0.05, 0.70, 0.99]
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    ex = pick_examples(_FixedProba(p), pd.DataFrame({"a": range(8)}), y)
    assert ex == {"true_negative": 1, "false_positive": 3, "false_negative": 5, "true_positive": 7}


def test_pick_examples_skips_missing_case():
    ex = pick_examples(_FixedProba([0.1, 0.9]), pd.DataFrame({"a": [0, 1]}), pd.Series([0, 1]))
    assert set(ex) == {"true_negative", "true_positive"}


def test_run_end_to_end(tmp_path):
    """The full CLI path writes every output and the numbers stay consistent."""
    from shap_analysis.dt_shap import run
    res = run(tmp_path)
    assert res["additivity_max_error"] < 1e-9
    assert (tmp_path / "global_importance.csv").stat().st_size > 0
    ex = pd.read_csv(tmp_path / "example_explanations.csv")
    assert set(ex["case"]) == {"true_positive", "true_negative", "false_positive", "false_negative"}
    for _, r in ex.iterrows():  # each row's SHAP values + base value rebuild its P(attack)
        shap_sum = sum(r[f"shap[{f}]"] for f in FEATURES)
        assert abs(r["base_value"] + shap_sum - r["p_attack"]) < 1e-9
    imp = pd.read_csv(tmp_path / "global_importance.csv")
    assert imp["feature"].iloc[0] == "tcp.time_delta"
    assert len(list(tmp_path.glob("*.png"))) == 7


def test_explain_returns_attack_class_only(exp, split):
    """explain() must return 2-D values for class 1, not the (rows, features, classes) cube."""
    assert exp.values.ndim == 2 and exp.base_values.shape == (len(split.X_test),)
