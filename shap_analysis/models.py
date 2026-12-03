"""Model definitions copied from the notebook (hyperparameters unchanged)."""
from sklearn.tree import DecisionTreeClassifier


def make_decision_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(criterion="gini", random_state=100, max_depth=10, min_samples_leaf=5)
