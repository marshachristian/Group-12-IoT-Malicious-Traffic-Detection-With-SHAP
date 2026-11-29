import matplotlib

matplotlib.use("Agg")

import pytest

from shap_analysis.data import load_split
from shap_analysis.models import make_decision_tree


@pytest.fixture(scope="session")
def split():
    return load_split()


@pytest.fixture(scope="session")
def dt_model(split):
    return make_decision_tree().fit(split.X_train, split.y_train)
