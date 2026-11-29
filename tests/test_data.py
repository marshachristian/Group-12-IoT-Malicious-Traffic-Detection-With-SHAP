"""Test 1: the refactored pipeline reproduces the notebook's DT results exactly."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from shap_analysis.data import FEATURES

NOTEBOOK_DT_CONFUSION = np.array([[32572, 48], [125, 23864]])


def test_split_shapes(split):
    assert list(split.X_train.columns) == FEATURES
    assert len(split.X_train) + len(split.X_test) == 188694
    assert len(split.X_test) == 56609


def test_decision_tree_matches_notebook(split, dt_model):
    pred = dt_model.predict(split.X_test)
    np.testing.assert_array_equal(confusion_matrix(split.y_test, pred), NOTEBOOK_DT_CONFUSION)
    assert abs(accuracy_score(split.y_test, pred) - 0.99694) < 1e-4


def test_label_counts():
    """Row and label counts printed in the authors' notebook."""
    from shap_analysis.data import LABEL, load_raw
    raw = load_raw()
    assert len(raw) == 188694
    assert raw[LABEL].value_counts().to_dict() == {0: 108568, 1: 80126}


def test_default_source_is_unzipped_folder():
    from shap_analysis import data
    assert data.DEFAULT_DIR.is_dir()
    assert all((data.DEFAULT_DIR / n).is_file() for n in data.CSV_ORDER)


def test_zip_and_folder_give_identical_data():
    """The zip fallback must load exactly what the folder loads."""
    from shap_analysis.data import DEFAULT_DIR, DEFAULT_ZIP, load_raw
    assert load_raw(DEFAULT_DIR).equals(load_raw(DEFAULT_ZIP))


def test_csv_order_is_alphabetical():
    """Alphabetical == the order sorted(os.listdir()) gives on every OS."""
    from shap_analysis.data import CSV_ORDER
    assert list(CSV_ORDER) == sorted(CSV_ORDER)


def test_csv_order_changes_the_result(monkeypatch):
    """Guard: a different file order gives a different split and different numbers.

    This is why the order is pinned. If this test ever fails, the order no longer matters
    and the pin can be relaxed; until then it documents the risk.
    """
    from shap_analysis import data
    from shap_analysis.models import make_decision_tree
    monkeypatch.setattr(data, "CSV_ORDER", tuple(reversed(data.CSV_ORDER)))
    s = data.load_split()
    pred = make_decision_tree().fit(s.X_train, s.y_train).predict(s.X_test)
    assert not np.array_equal(confusion_matrix(s.y_test, pred), NOTEBOOK_DT_CONFUSION)
