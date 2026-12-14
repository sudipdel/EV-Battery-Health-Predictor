# EV Battery Health Predictor using Machine Learning

## 1. Executive Summary

This report documents the complete workflow used to classify battery discharge cycles as **Healthy**, **Degrading**, or **Critical** using real NASA Li-ion battery-aging measurements. The cleaned sample-level dataset contains **137,651 real measurement records** and **503 real discharge cycles** from batteries B0005, B0006, B0007, and B0018. No synthetic, interpolated, noisy, or artificially duplicated records were added.

The raw data are time-series measurements. Therefore, all cleaned sample rows are retained for traceability, but the classifier is trained on one summarized row per physical discharge cycle. State of Health is calculated as measured discharge capacity divided by the nominal 2.0 Ah capacity reference, multiplied by 100. The assignment-defined classes are Healthy (>=90%), Degrading (75% to <90%), and Critical (<75%).

The final model is a constrained Random Forest with 100 trees, maximum depth 4, minimum leaf size 8, `sqrt` feature selection, balanced class weighting, and random seed 65. Capacity and SoH are excluded from model inputs to avoid target leakage. The primary experiment trains on B0005, B0006, B0007 and tests on completely unseen B0018.

**Main result:** held-out B0018 accuracy = **98.08%**. Training accuracy = **98.50%**, giving a **0.42 percentage-point** gap. Leave-one-battery-out validation gives **96.77% mean unseen-battery accuracy** with a **2.33 percentage-point mean training-test gap**.

## 2. Dataset and Experimental Structure

The project uses a public CSV extraction of discharge measurements from four NASA Li-ion battery-aging cells. The sample-level measurements contain voltage, current, temperature, time, discharge capacity, and identifying fields.

| Battery | Sample records | Discharge cycles | Min SoH | Max SoH |
|---|---:|---:|---:|---:|
| B0005 | 33,729 | 123 | 70.35% | 92.82% |
| B0006 | 29,561 | 109 | 70.25% | 101.77% |
| B0007 | 47,656 | 167 | 70.31% | 94.55% |
| B0018 | 26,705 | 104 | 70.28% | 92.75% |
| **Total** | **137,651** | **503** | | |

A random row-level train/test split was avoided because many measurements come from the same physical cycle and battery. The sample-level dataset is therefore kept for the assignment output, while cycle-level aggregation is used for modelling.

## 3. Data Cleaning

Numeric measurement fields were converted to numeric values. Rows missing required measurements and exact duplicates were removed. No missing values were replaced using interpolation, Gaussian perturbation, or synthetic data generation.

The cleaned dataset has 137,651 sample-level records.

## 4. SoH Calculation and Health Labels

**SoH (%) = measured discharge capacity / 2.0 Ah x 100**

The project-defined health classes are:

- Healthy: SoH >= 90%
- Degrading: 75% <= SoH < 90%
- Critical: SoH < 75%

Cycle counts: Healthy = 132, Degrading = 243, Critical = 128. These class definitions are project-specific and are not official NASA labels.

## 5. Feature Engineering

Each complete discharge cycle is summarized using voltage, current, temperature, timing, energy, and sample-count features. Examples include voltage minimum/mean/maximum/standard deviation, current minimum/mean/maximum/standard deviation, temperature minimum/mean/maximum, temperature rise, discharge duration, energy delivered, and sample count.

Capacity and SoH are excluded because they directly define the target. Cycle index is also excluded from the final classifier feature list so the model is less able to use cycle position as a shortcut for aging.

## 6. Model

A Random Forest classifier is used because it is simple, suitable for small tabular data, handles non-linear relationships, and does not require feature standardization. The executed model uses 100 trees, maximum depth 4, minimum samples per leaf 8, `max_features='sqrt'`, balanced class weighting, random seed 65, and all CPU cores.

## 7. Main Evaluation

The primary test set is all 104 discharge cycles of B0018. The model is trained only on B0005, B0006, and B0007.

- Training accuracy: **98.50%**
- Held-out B0018 accuracy: **98.08%**
- Training-test gap: **0.42 percentage points**
- Macro precision: **98.04%**
- Macro recall: **98.89%**
- Macro F1-score: **98.42%**

Confusion matrix:

```text
               Predicted
               Healthy  Degrading  Critical
True Healthy       12        0         0
True Degrading      0       58         2
True Critical       0        0        32
```

Only two B0018 cycles are misclassified, both Degrading cycles predicted as Critical.

## 8. Overfitting Check

The main train/test gap is only 0.42 percentage points. This does not show the usual large training-to-unseen-test performance drop. However, it should not be interpreted as proof that overfitting is impossible.

## 9. Leave-One-Battery-Out Validation

| Test battery | Training accuracy | Unseen test accuracy | Gap | Test cycles |
|---|---:|---:|---:|---:|
| B0005 | 99.21% | 98.37% | 0.84% | 123 |
| B0006 | 98.98% | 95.41% | 3.57% | 109 |
| B0007 | 99.70% | 95.21% | 4.49% | 167 |
| B0018 | 98.50% | 98.08% | 0.42% | 104 |
| **Mean** | | **96.77%** | **2.33% mean gap** | |

The mean unseen-battery accuracy is 96.77% with 1.69% standard deviation. This provides stronger evidence of cross-battery generalization than a single holdout, while the small number of physical batteries remains an important limitation.

## 10. Visual Analysis

The SoH-versus-cycle plot shows a broad decline in health as cycling progresses, with local fluctuations and battery-specific differences. Mean discharge voltage also generally declines across cycling. The health-distribution chart shows that the Degrading class is the largest group, while Healthy and Critical have similar counts.

## 11. Limitations

1. Only four physical batteries are available, so the number of independent experimental units is small.
2. The health thresholds are defined for this assignment and are not official NASA labels.
3. The model has been evaluated only within this selected NASA-derived dataset.
4. The model uses cycle summaries rather than complete waveform sequences.
5. Production battery-health estimation would require broader validation on more cells, conditions, and battery systems.

## 12. Conclusion

The project demonstrates a complete and reproducible workflow from real battery time-series measurements to cycle-level feature engineering, classification, confusion-matrix analysis, overfitting checks, cross-battery validation, and visualization. The constrained Random Forest achieves 98.08% accuracy on the unseen B0018 battery and 96.77% mean accuracy across leave-one-battery-out validation. These results support the use of the workflow as an educational baseline while making clear that the small number of physical batteries limits broader generalization.
