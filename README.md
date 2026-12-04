# Explainable AI (SHAP) Extension: Malicious Traffic Detection in IoT Healthcare Environment

## Base Research Paper

* **Title:** A Framework for Malicious Traffic Detection in IoT Healthcare Environment
* **Authors:** Faisal Hussain, Syed Ghazanfar Abbas, Ghalib A. Shah, Ivan Miguel Pires, Ubaid U. Fayyaz, Farrukh Shahzad, Nuno M. Garcia, Eftim Zdravevski
* **Journal:** *Sensors* (MDPI), Vol. 21, Issue 9, Article 3025 (Published: April 25, 2021)
* **URL:** https://www.mdpi.com/1424-8220/21/9/3025
* **DOI:** https://doi.org/10.3390/s21093025

---

## Project Overview & Functionality Status

This repository reproduces the baseline machine learning intrusion detection framework from Hussain et al. (2021) on the IoT-Flock healthcare dataset and extends it with SHAP (SHapley Additive exPlanations) to interpret model decisions at both global and packet levels. The project also explores SHAP-based feature selection and model retraining to investigate whether reduced feature sets can maintain effective malicious traffic detection while improving computational efficiency.

### What Currently Works

- **Baseline Reproduction (`Code/FeaturesSelection & Classification.ipynb`):** Full preprocessing, feature selection, and evaluation across all 6 baseline classifiers (Naive Bayes, K-Nearest Neighbors, Random Forest, AdaBoost, Logistic Regression, and Decision Tree). Logistic Regression, Random Forest, Decision Tree, and Naive Bayes match the published confusion matrices down to the exact packet count.
- **Logistic Regression (`LogR`) SHAP Explainability (`Code/FeaturesSelection & Classification.ipynb` & `marsha_retrained_LogR/`):**

  - Global feature importance via `shap.LinearExplainer` (beeswarm summary plot and mean `|SHAP|` bar chart).
  - Local error diagnostics via SHAP waterfall plots for False Positive (`FP = 2,549`) and False Negative (`FN = 119`) packets.
  - Packet-level explanation utility (`explain_packet(idx)`) outputting predicted class, probability confidence score, and top contributing network features.
  - **Model Retraining (`marsha_retrained_LogR/LogR_top3.py`):** Retrains Logistic Regression exclusively on its top 3 SHAP-ranked features (`tcp.time_delta`, `tcp.flags.push`, `mqtt.msgtype`) using the exact baseline preprocessing (`fs2`, `fillna(0)`, `LabelEncoder`), `random_state=100` split, and default `linear_model.LogisticRegression()` parameters (a 70% reduction in input features).
  - **Comparative Performance Analysis:** Retaining only `tcp.time_delta`, `tcp.flags.push`, and `mqtt.msgtype` preserves nearly identical detection performance—accuracy drops by just **0.29 percentage points** (`95.2870%` to `94.9990%`) and recall remains virtually unchanged (`99.5039%` to `99.4956%`, increasing False Negatives by only 2 packets from `119` to `121`):
    | Metric             | Baseline LogR (10 Features) | Reduced LogR (`tcp.time_delta`, `tcp.flags.push`, `mqtt.msgtype`) |
    | ------------------ | --------------------------: | ----------------------------------------------------------------------: |
    | Number of Features |                          10 |                                                                       3 |
    | Accuracy           |                    95.2870% |                                                                94.9990% |
    | Precision          |                    90.3516% |                                                                89.8036% |
    | Recall             |                    99.5039% |                                                                99.4956% |
    | F1-Score           |                    94.7072% |                                                                94.4015% |
    | False Negatives    |                         119 |                                                                     121 |


  ```

  ```
- **Naive Bayes (`NB`) SHAP Explainability (`dori_naive_bayes/`, `Dori-NB-SHAP` branch):** Notebook `nb_shap_retrain.ipynb` with helper script `nb_explain.py`. Uses the shared data loader (`shap_analysis/data.py`) and reproduces the paper's Naive Bayes confusion matrix exactly (`[[32583, 37], [11471, 12518]]`).

  - Exact SHAP values for all 56,609 test packets (Naive Bayes is additive per feature), verified by an additivity check and cross-checked against `shap.KernelExplainer`.
  - Global importance (bar chart, beeswarm), caught-vs-missed attack comparison, waterfall plots, and a packet-level demo (`explain_packet()`).
  - Main finding: `tcp.flags.push` is always 1 in normal traffic, so Naive Bayes treats "push = 1" as proof of normal traffic; all 11,471 missed attacks have push = 1. Four flags never change in normal traffic (`ack`, `push`, `reset`, `retain`), so removing push alone drops recall to 6.72%.
  - Model Retraining: Retrains Naive Bayes using only its top 3 SHAP features (`tcp.flags.push`, `tcp.flags.ack`, `tcp.flags.reset`), keeping the same model settings and train/test split (70% fewer input features). Unlike Random Forest, whose top features are timing-based, Naive Bayes's top features are on/off TCP flags.
  - Comparative Performance Analysis: The reduced model performs almost the same as the baseline (78.71% vs 79.67% accuracy), which shows the baseline was relying almost entirely on those three flags. False positives drop to 0, but missed attacks rise from 11,471 to 12,051.| Metric             | Baseline NB | Reduced NB |
    | ------------------ | ----------: | ---------: |
    | Number of Features |          10 |          3 |
    | Accuracy           |    79.6711% |   78.7119% |
    | Precision          |    99.7053% |  100.0000% |
    | Recall             |    52.1823% |   49.7645% |
    | F1-Score           |    68.5092% |   66.4570% |
    | False Negatives    |      11,471 |     12,051 |
- **Decision Tree (`DT`) SHAP Explainability (`notebooks/DT_SHAP_demo.ipynb` & `outputs/dt/`):** Dedicated Decision Tree SHAP notebook with exported beeswarm, mean `|SHAP|`, SHAP vs. Gini comparison, and TP/TN/FP/FN waterfall plots.
- **K-Nearest Neighbors (`KNN`) SHAP Explainability (`Code/FeaturesSelection & Classification.ipynb`):** Appended directly below the Logistic Regression SHAP cells using `shap.KernelExplainer` (evaluated on a sampled subset of `X_train` and `X_test` for computational efficiency) to generate global summary/bar plots, FP/FN waterfall plots, and individual packet feature attributions (`explain_knn_packet(idx)`).
- **Random Forest (`RF`) SHAP Explainability (`Code/FeaturesSelection & Classification.ipynb`):** Appended at the bottom of the main classification notebook to provide SHAP feature importance and prediction explanations for the Random Forest classifier.

  - Model Retraining: Retrains the Random Forest using only the three selected features while preserving the original hyperparameters and training/testing split, achieving a 70% reduction in input features.
  - Comparative Performance Analysis: Compares classification metrics, confusion matrices, error rates, and computational efficiency. The reduced model maintains comparable     performance, achieving 99.7085% accuracy compared to the baseline's 99.7068%, while reducing false negatives from 117 to 113.| Metric             | Baseline RF | Reduced RF |
    | ------------------ | ----------: | ---------: |
    | Number of Features |          10 |          3 |
    | Accuracy           |    99.7068% |   99.7085% |
    | Precision          |    99.7952% |   99.7827% |
    | Recall             |    99.5123% |   99.5290% |
    | F1-Score           |    99.6535% |   99.6557% |
    | False Negatives    |         117 |        113 |
- **Pre-extracted Test/Demo Data:** All three processed dataset CSVs (`Attack.csv`, `environmentMonitoring.csv`, `patientMonitoring.csv`) are included directly in `ICUDatasetProcessed/` for immediate execution.

---

## How to Clone, Setup, and Reproduce Results

### 1. Clone the Repository

```bash
git clone https://github.com/marshachristian/Group-12-IoT-Malicious-Traffic-Detection-With-SHAP.git
cd Group-12-IoT-Malicious-Traffic-Detection-With-SHAP
```

### 2. Install Dependencies

Use Python 3.10 to 3.13 (the pinned numpy/scikit-learn need 3.10+, and numpy 2.2 has no Python 3.14 build yet). Then install the required packages:

```bash
pip install jupyter ipykernel numpy pandas scikit-learn shap matplotlib
```

### 3. Verify Dataset Location

The repository already includes the unzipped CSV datasets inside `ICUDatasetProcessed/`:

* `ICUDatasetProcessed/Attack.csv`
* `ICUDatasetProcessed/environmentMonitoring.csv`
* `ICUDatasetProcessed/patientMonitoring.csv`

*(Note: `pcap2Csv.py` is preserved from the original repository if converting raw `.pcap` captures, but does not need to be run to reproduce the paper's results.)*

### 4. Run the Notebook

1. Open `Code/FeaturesSelection & Classification.ipynb` in VS Code or Jupyter Notebook.
2. Select your Python 3 kernel.
3. Click **Run All** to execute preprocessing, reproduce the 6 baseline classifier metrics/confusion matrices, and generate the Logistic Regression SHAP visualizations and packet-level explanations at the bottom of the notebook.

---

## Academic Lineage & Scholarly References

### 1. Foundational Prior Research

- **Citation:** Hussain, F., Abbas, S. G., Husnain, M., Fayyaz, U. U., Shahzad, F., & Shah, G. A. (2020). *IoT-Flock: An Open-source Framework for IoT Traffic Generation*. In **2020 International Conference on Emerging Trends in Smart Technologies (ICETST)** (pp. 1–6). IEEE. https://doi.org/10.1109/ICETST49965.2020.9080732
- **Lineage Connection:** This paper introduced **IoT-Flock**, the open-source traffic generator and architectural blueprint used by Hussain et al. (2021) to simulate the ICU healthcare testbed (patient monitoring devices, environment sensors, and MQTT/CoAP cyberattacks) and generate the exact dataset evaluated in this repository.

### 2. Contemporary Follow-Up Research

- **Citation:** Hernandez-Jaimes, M. L., Martinez-Cruz, A., Ramírez-Gutiérrez, K. A., & Feregrino-Uribe, C. (2023). *Artificial intelligence for IoMT security: A review of intrusion detection systems, attacks, datasets and Cloud-Fog-Edge architectures*. **Internet of Things** (Elsevier), Vol. 23, Article 100887. https://doi.org/10.1016/j.iot.2023.100887
- **Lineage Connection:** This study cites Hussain et al. (2021) and incorporates their IoT healthcare traffic framework and dataset into a broader taxonomy of Internet of Medical Things (IoMT) intrusion detection systems. It builds on the baseline ML findings by comparing detection performance across Cloud-Fog-Edge architectures and analyzing dataset characteristics and evaluation gaps for modern IoMT security.

## Original Repository BibTeX

```bibtex
@Article{s21093025,
  AUTHOR = {Hussain, Faisal and Abbas, Syed Ghazanfar and Shah, Ghalib A. and Pires, Ivan Miguel and Fayyaz, Ubaid U. and Shahzad, Farrukh and Garcia, Nuno M. and Zdravevski, Eftim},
  TITLE = {A Framework for Malicious Traffic Detection in IoT Healthcare Environment},
  JOURNAL = {Sensors},
  VOLUME = {21},
  YEAR = {2021},
  NUMBER = {9},
  ARTICLE-NUMBER = {3025},
  URL = {https://www.mdpi.com/1424-8220/21/9/3025},
  ISSN = {1424-8220},
  DOI = {10.3390/s21093025}
}
```
