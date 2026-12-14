# EV Battery Health Predictor

**Machine Learning Classification using Real NASA Li-ion Battery Aging Measurements**

An end-to-end machine learning workflow built in a VS Code Jupyter environment that classifies physical battery discharge cycles into three health states—**Healthy**, **Degrading**, or **Critical**—using real NASA Li-ion battery-aging time-series data.

---

## 📌 Project Overview

Rather than treating individual sensor rows as independent examples (which inflates sample size and risks data leakage), this project aggregates raw time-series measurements into **one summarized feature row per physical discharge cycle**. 

To evaluate true generalization on unseen hardware, the primary experiment trains a constrained Random Forest classifier on three batteries (`B0005`, `B0006`, `B0007`) and tests it on a completely held-out fourth battery (`B0018`), achieving **98.08% unseen test accuracy**.

---

## 📊 Dataset & Health Definitions

The dataset consists of **137,651 sample-level measurements** across **503 physical discharge cycles** from four NASA Li-ion batteries. Cleaning is strictly conservative—no synthetic interpolation or artificial rows are generated.

### Battery Inventory

| Battery ID | Sample Records | Discharge Cycles | Min SoH (%) | Max SoH (%) |
| :--- | :---: | :---: | :---: | :---: |
| **B0005** | 33,729 | 123 | 70.35% | 92.82% |
| **B0006** | 29,561 | 109 | 70.25% | 101.77% |
| **B0007** | 47,656 | 167 | 70.31% | 94.55% |
| **B0018** | 26,705 | 104 | 70.28% | 92.75% |
| **Total** | **137,651** | **503** | — | — |

### State of Health (SoH) Classification Rules
State of Health is computed relative to a nominal **2.0 Ah** reference capacity:
$$\text{SoH (\%)} = \left(\frac{\text{Measured Discharge Capacity}}{2.0\text{ Ah}}\right) \times 100$$

Cycles are mapped into three project-defined target classes:
* **Healthy** ($\text{SoH} \ge 90\%$): **132 cycles** (26.24%)
* **Degrading** ($75\% \le \text{SoH} < 90\%$): **243 cycles** (48.31%)
* **Critical** ($\text{SoH} < 75\%$): **128 cycles** (25.45%)

---

## ⚙️ Feature Engineering & Leakage Prevention

Each discharge cycle is summarized into numerical features derived strictly from measured discharge behavior:
* **Voltage:** Min, mean, max, standard deviation
* **Current:** Min, mean, max, standard deviation
* **Temperature:** Min, mean, max, temperature rise
* **Timing:** Sample count, discharge duration (s)
* **Energy:** Total electrical energy delivered (Wh)

> **Target Leakage Prevention:** `Capacity`, `SoH`, and `Cycle Index` are deliberately excluded from the input features. Because capacity directly defines SoH (and thus the target label) and cycle index acts as an aging shortcut, excluding them forces the model to infer health solely from electrical and thermal discharge characteristics.

---

## 🧠 Model Architecture & Validation

A deliberately constrained `RandomForestClassifier` is used to prevent overfitting on small tabular data:
* **Trees (`n_estimators`):** 100
* **Max Depth (`max_depth`):** 4
* **Min Samples per Leaf (`min_samples_leaf`):** 8
* **Max Features (`max_features`):** `sqrt`
* **Class Weighting (`class_weight`):** `balanced`
* **Random State:** 65

---

## 📈 Evaluation Results

### 1. Primary Holdout Experiment (Train: B0005, B0006, B0007 | Test: B0018)
Evaluated on 104 unseen discharge cycles from battery `B0018` (102 correct, 2 misclassified):
* **Training Accuracy:** 98.50%
* **Held-Out Test Accuracy:** **98.08%** (0.42 percentage-point train-test gap)
* **Macro F1-Score:** 98.42% | **Weighted F1-Score:** 98.09%

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy** | 1.0000 | 1.0000 | 1.0000 | 12 |
| **Degrading** | 1.0000 | 0.9667 | 0.9831 | 60 |
| **Critical** | 0.9412 | 1.0000 | 0.9697 | 32 |

### 2. Leave-One-Battery-Out (LOBO) Cross-Validation
To verify consistency across all four physical units, each battery was held out in turn:

| Held-Out Battery | Training Accuracy | Unseen Test Accuracy | Train-Test Gap | Test Cycles |
| :--- | :---: | :---: | :---: | :---: |
| **B0005** | 99.21% | 98.37% | 0.84% | 123 |
| **B0006** | 98.98% | 95.41% | 3.57% | 109 |
| **B0007** | 99.70% | 95.21% | 4.49% | 167 |
| **B0018** | 98.50% | 98.08% | 0.42% | 104 |
| **Mean Summary** | — | **96.77%** ($\pm 1.69\%$) | **2.33%** | **503** |

---

## 📂 Repository Outputs & Deliverables

Running the workflow generates the following reproducible artifacts:

| Category | File Name(s) |
| :--- | :--- |
| **Datasets** | `cleaned_battery_health_dataset.csv`, `basic_statistics.csv`, `cycle_level_features.csv` |
| **Model & Metadata** | `battery_health_random_forest.joblib`, `model_summary.json` |
| **Visualizations** | `confusion_matrix.png`, `confusion_matrix_blue_report.png`, `voltage_vs_cycle_count.png`, `health_status_distribution.png`, `soh_vs_cycle_count.png` |
| **Documentation** | `report_detailed.md`, `EV_Battery_Health_Predictor_Report_DETAILED.pdf` |

---

## ⚠️ Limitations & Scope

* **Small Physical Sample Size:** While the dataset contains over 137k sensor rows, it represents only **four physical battery cells**. Results serve as a reproducible educational baseline rather than a production-ready BMS model.
* **Custom Thresholds:** The 90% and 75% SoH boundaries are project-specific definitions and not official NASA classifications.
* **Domain Generalization:** Performance is validated within this specific NASA Li-ion dataset and does not guarantee generalization across different cell chemistries, manufacturers, or operating profiles.

