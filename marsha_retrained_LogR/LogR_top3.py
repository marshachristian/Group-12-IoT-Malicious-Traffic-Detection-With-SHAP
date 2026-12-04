"""
Top-3 SHAP Feature Retraining & Comparison for Logistic Regression
"""

import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn import linear_model, preprocessing
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "ICUDatasetProcessed")

# load and combine all three csv files
csv_files = ["Attack.csv", "environmentMonitoring.csv", "patientMonitoring.csv"]
df1 = pd.DataFrame()

for csv_name in csv_files:
    df_part = pd.read_csv(os.path.join(DATA_DIR, csv_name), low_memory=False)
    df_part.fillna(0, inplace=True)
    df1 = pd.concat([df1, df_part], ignore_index=True)

# subset to the 10 baseline features + label
fs2 = [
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
    "label",
]
df1 = df1[fs2].copy()

label_encoder = preprocessing.LabelEncoder()
df1["mqtt.hdrflags"] = label_encoder.fit_transform(df1["mqtt.hdrflags"].astype(str))

# exact train/test split for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    df1.drop(labels=["label"], axis=1),
    df1["label"].astype(int),
    test_size=0.3,
    random_state=100,
)

# train logr on all 10 baseline features
logr_full = linear_model.LogisticRegression()
logr_full.fit(X_train, y_train)
y_pred_full = logr_full.predict(X_test)

print("Baseline Confusion Matrix (All 10 Baseline Features):")
print(confusion_matrix(y_test, y_pred_full))

# identify top 3 SHAP features
explainer = shap.LinearExplainer(logr_full, X_train)
shap_values = explainer(X_test)

shap_arr = np.asarray(shap_values.values)
if shap_arr.ndim == 3:
    attack_idx = list(logr_full.classes_).index(1)
    shap_arr = shap_arr[:, :, attack_idx]

mean_abs_shap = np.abs(shap_arr).mean(axis=0)
top3_indices = np.argsort(mean_abs_shap)[::-1][:3]
top3_features = list(X_train.columns[top3_indices])

print("\n" + "=" * 60)
print("Top 3 SHAP Features (Logistic Regression):", top3_features)
for rank, idx in enumerate(top3_indices, start=1):
    print(f"  {rank}. {X_train.columns[idx]} (mean |SHAP| = {mean_abs_shap[idx]:.4f})")
print("=" * 60)

# train logr on top 3 SHAP features only
X_train_top3 = X_train[top3_features]
X_test_top3 = X_test[top3_features]

logr_top3 = linear_model.LogisticRegression()
logr_top3.fit(X_train_top3, y_train)
y_pred_top3 = logr_top3.predict(X_test_top3)

# build comparison table
results = pd.DataFrame(
    {
        "Model": [
            f"Full Baseline ({X_train.shape[1]} features)",
            f"Top-3 SHAP Only ({', '.join(top3_features)})",
        ],
        "Accuracy (%)": [
            accuracy_score(y_test, y_pred_full) * 100,
            accuracy_score(y_test, y_pred_top3) * 100,
        ],
        "Precision (%)": [
            precision_score(y_test, y_pred_full) * 100,
            precision_score(y_test, y_pred_top3) * 100,
        ],
        "Recall (%)": [
            recall_score(y_test, y_pred_full) * 100,
            recall_score(y_test, y_pred_top3) * 100,
        ],
        "F1-Score (%)": [
            f1_score(y_test, y_pred_full) * 100,
            f1_score(y_test, y_pred_top3) * 100,
        ],
    }
)

print("\nPerformance Comparison:")
print(results.round(4).to_string(index=False))

print("\nTop-3 SHAP Features Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_top3))

# save results to CSV and generate bar chart
csv_out = os.path.join(BASE_DIR, "top3_comparison.csv")
results.round(4).to_csv(csv_out, index=False)

metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]
full_vals = results.loc[0, metrics].values.astype(float)
top3_vals = results.loc[1, metrics].values.astype(float)

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
rects1 = ax.bar(
    x - width / 2,
    full_vals,
    width,
    label=f"Full Baseline ({X_train.shape[1]} features)",
)
rects2 = ax.bar(
    x + width / 2,
    top3_vals,
    width,
    label="Top-3 SHAP Features Only",
)

ax.set_ylabel("Score (%)")
ax.set_title("Logistic Regression: Full Features vs. Top-3 SHAP Features")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 105)
ax.legend()

for rect in list(rects1) + list(rects2):
    h = rect.get_height()
    ax.annotate(
        f"{h:.2f}%",
        xy=(rect.get_x() + rect.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )

plt.tight_layout()
fig_out = os.path.join(BASE_DIR, "top3_comparison.png")
plt.savefig(fig_out, dpi=300)
print(f"\nSaved comparison table to: {csv_out}")
print(f"Saved comparison chart to: {fig_out}")