# SHAP explanations

Each teammate adds SHAP to one of the paper's classifiers. Shared pieces:

- `data.py` loads the processed ICU dataset from `ICUDatasetProcessed/` (falls back to
  `ICU_Dataset/ICUDatasetProcessed.zip`) and reproduces the notebook's preprocessing exactly (fs2 features, `mqtt.hdrflags`
  label-encoded, 70/30 split, `random_state=100`). Import `load_split()` instead of rewriting it.
- `models.py` holds the notebook's model definitions with unchanged hyperparameters.

## Setup (local)

Python 3.10 to 3.13. Run from the repo root.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
py -3.13 -m venv .venv          # any of 3.10-3.13; check with: py --list
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` once in that window, or use
**Command Prompt** instead: `.venv\Scripts\activate.bat`.

After activating, the commands below are the same on every OS (use `python`, not `python3`).

## Decision Tree (`dt_shap.py`)

```bash
python -m shap_analysis.dt_shap      # writes plots + CSVs to outputs/dt/
pytest                               # 19 tests, ~10 s
jupyter notebook notebooks/DT_SHAP_demo.ipynb
```

**Method:** `shap.TreeExplainer`, path-dependent mode. It is exact for a single tree and needs no
background data. It explains `P(attack)`, so for every test row the base value plus the SHAP
values equals `predict_proba[:, 1]` (checked by the tests).

**Outputs (`outputs/dt/`):**

| File | What it shows |
|---|---|
| `bar_mean_abs_shap.png` | Global importance: mean \|SHAP\| over all 56,609 test rows |
| `beeswarm.png` | Direction of each feature's effect (5,000-row sample) |
| `shap_vs_gini.png` | SHAP importance vs. the tree's built-in Gini importance |
| `waterfall_*.png` | One true positive, true negative, false positive, false negative |
| `global_importance.csv` | Numbers behind the bar chart, with both rankings |
| `example_explanations.csv` | Feature values and SHAP values for the four waterfall rows |

**Tests:** baseline confusion matrix matches the notebook; additivity on every test row;
output shape and feature order; unused features get exactly zero; a toy dataset where only one
feature carries signal; determinism; all four cases found; plots written.

**Caveat:** `mqtt.hdrflags` is label-encoded, so "high" and "low" on the beeswarm color bar
mean nothing for that feature. Read its SHAP values, not its colors.
