# Explainable AI (SHAP) Extension: Malicious Traffic Detection in IoT Healthcare Environment

## Base Research Paper

* **Title:** A Framework for Malicious Traffic Detection in IoT Healthcare Environment
* **Authors:** Faisal Hussain, Syed Ghazanfar Abbas, Ghalib A. Shah, Ivan Miguel Pires, Ubaid U. Fayyaz, Farrukh Shahzad, Nuno M. Garcia, Eftim Zdravevski
* **Journal:** *Sensors* (MDPI), Vol. 21, Issue 9, Article 3025 (Published: April 25, 2021)
* **URL:** https://www.mdpi.com/1424-8220/21/9/3025
* **DOI:** https://doi.org/10.3390/s21093025

---

## Project Overview & Functionality Status

This repository reproduces the baseline machine learning intrusion detection framework from Hussain et al. (2021) on the IoT-Flock healthcare dataset and extends it with **SHAP (SHapley Additive exPlanations)** to interpret model decisions at both global and packet levels.

### What Currently Works

* **Baseline Reproduction (`Code/FeaturesSelection & Classification.ipynb`):** Full preprocessing, feature selection, and evaluation across all 6 baseline classifiers (Naive Bayes, K-Nearest Neighbors, Random Forest, AdaBoost, Logistic Regression, and Decision Tree). Logistic Regression, Random Forest, Decision Tree, and Naive Bayes match the published confusion matrices down to the exact packet count.
* **Logistic Regression (`LogR`) SHAP Explainability:**
  * Global feature importance via `shap.LinearExplainer` (beeswarm summary plot and mean `|SHAP|` bar chart).
  * Local error diagnostics via SHAP waterfall plots for False Positive (`FP = 2,549`) and False Negative (`FN = 119`) packets.
  * Packet-level explanation utility (`explain_packet(idx)`) outputting predicted class, probability confidence score, and top contributing network features.
* **Pre-extracted Test/Demo Data:** All three processed dataset CSVs (`Attack.csv`, `environmentMonitoring.csv`, `patientMonitoring.csv`) are included directly in `ICUDatasetProcessed/` for immediate execution.
* **K-Nearest Neighbor (`KNN`) SHAP Explainability:**
  * Showcasing which features have the most-least influence when deciding via `shap.KernelExplainer`.
  * Sample batch test used as input for the SHAP explainer. Small scale test currently hard-coded is 10 entries from the training set, and 5 are taken from the small scale sample to provide explanation. Increasing the sample size and number used to explain can be increased.
  * Waterfall plots and table showcasing the decisions made that pushed False Positive (total `FP = 69`) and False Negative (total `FN = 122`) packets.
  * Includes one example of a false positive and false negative from the initial training dataset for KNN. Waterfall plot and table correspond to the 1 random examples. 

### What Is Pending / In Progress

* **Additional Classifier SHAP Modules:** SHAP explainability extensions for the remaining four classifiers selected by group members (Decision Tree, Random Forest, Naive Bayes, and AdaBoost (filler for Andrea)) are currently being integrated from teammate branches into the main notebook.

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
