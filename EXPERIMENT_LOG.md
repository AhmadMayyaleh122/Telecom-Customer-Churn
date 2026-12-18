# Experiment Log

Source: saved outputs in [Machine_Project.ipynb](Machine_Project.ipynb) at commit `34b7a24`; the app and model are at `7d3f7d7`. All cross-validation entries below are mean scores across five stratified group folds on the 2,514 training records, unless otherwise stated. The fixed group-separated holdout comprises 636 records.

## 1. Data preparation

| Experiment | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|
| KNN (k=5), Scaling only | 86.66 | 79.14 | 82.72 |
| KNN (k=5), log1p SMS + Scaling | 85.82 | 76.19 | 80.65 |

| Training feature | Original skewness | After log1p |
|---|---:|---:|
| Seconds of Use | 1.30 | -2.64 |
| Frequency of SMS | 1.92 | -0.21 |
| Customer Value | 1.39 | -1.44 |

Scaling only was preferred for the main KNN comparison. The unsuccessful SMS log transformation is retained in the notebook.

## 2. Model comparison

| Model | Precision (%) | Recall (%) | F1 (%) | ROC-AUC (%) |
|---|---:|---:|---:|---:|
| Random Forest | 89.16 | 84.76 | 86.78 | 98.74 |
| KNN scaled | 86.66 | 79.14 | 82.72 | 96.07 |
| KNN scaled + PCA 95% | 81.69 | 79.82 | 80.65 | 95.02 |
| Decision Tree | 82.80 | 76.57 | 79.50 | 88.86 |
| Random Forest scaled + PCA 95% | 85.34 | 70.54 | 77.16 | 96.79 |
| SVM scaled | 93.56 | 50.13 | 64.94 | 96.59 |
| SVM scaled + PCA 95% | 86.95 | 45.87 | 59.73 | 92.75 |
| Logistic Regression scaled | 78.36 | 42.60 | 54.91 | 93.11 |
| KNN raw | 52.56 | 40.33 | 45.50 | 79.95 |
| Dummy majority class | 0.00 | 0.00 | 0.00 | 50.00 |
| SVM raw | 0.00 | 0.00 | 0.00 | 71.92 |

Scratch KNN (NumPy, Euclidean distance, uniform voting, k=5) agreed with scikit-learn on 634 of 636 identically preprocessed holdout predictions (99.69%). Two differences remain unexplained; distance ties or neighbor ordering are possible causes.

### Out-of-fold confusion matrices, default decision rules

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Dummy | 2120 | 0 | 394 | 0 |
| KNN scaled | 2072 | 48 | 82 | 312 |
| SVM scaled | 2106 | 14 | 198 | 196 |
| Logistic Regression | 2073 | 47 | 227 | 167 |
| Decision Tree | 2057 | 63 | 93 | 301 |
| Random Forest | 2077 | 43 | 60 | 334 |

Pooled confusion matrices and the mean fold metrics use different aggregation methods. Random Forest was selected because it had the best original mean CV F1. Scaling yielded a 37.22-point F1 increase for KNN and substantially improved SVM recall. PCA retained 95% of variance within each fold and reduced performance for all three tested models.

## 3. Random Forest hyperparameter grid

The grid fixed 200 trees and varied depth and minimum leaf size. Each cell contains mean training F1 / mean validation F1.

| Depth | Leaf 1 | Leaf 3 | Leaf 5 |
|---|---|---|---|
| 2 | .4788 / .4566 | .4788 / .4566 | .4774 / .4540 |
| 4 | .6813 / .6524 | .6780 / .6499 | .6747 / .6462 |
| 8 | .8999 / .8216 | .8831 / .8143 | .8690 / .7958 |
| 16 | .9699 / .8659 | .9346 / .8476 | .9053 / .8338 |
| Unlimited | .9698 / .8678 | .9349 / .8494 | .9050 / .8338 |

The shallow models underfit, and the deeper models show a growing training-validation gap. Unlimited depth and leaf size 1 maximize validation F1 among the tested settings.

## 4. Decision threshold

Pooled out-of-fold scores from the selected Random Forest were evaluated with a hypothetical cost `3 × FN + FP`. This is a relative workload/retention trade-off, not a monetary estimate.

| Threshold | Precision | Recall | F1 | FP | FN | Cost |
|---:|---:|---:|---:|---:|---:|---:|
| .05 | .4670 | .9873 | .6341 | 444 | 5 | 459 |
| .10 | .5845 | .9746 | .7307 | 273 | 10 | 303 |
| .15 | .6737 | .9746 | .7967 | 186 | 10 | 216 |
| .20 | .7243 | .9670 | .8283 | 145 | 13 | 184 |
| .25 | .7812 | .9518 | .8581 | 105 | 19 | 162 |
| **.30** | **.8096** | **.9391** | **.8696** | **87** | **24** | **159** |
| .35 | .8322 | .9061 | .8676 | 72 | 37 | 183 |
| .40 | .8462 | .8934 | .8691 | 64 | 42 | 190 |
| .45 | .8589 | .8807 | .8697 | 57 | 47 | 198 |
| .50 | .8862 | .8503 | .8679 | 43 | 59 | 220 |
| .55 | .9107 | .8020 | .8529 | 31 | 78 | 265 |
| .60 | .9304 | .7462 | .8282 | 22 | 100 | 322 |
| .65 | .9537 | .6802 | .7941 | 13 | 126 | 391 |
| .70 | .9570 | .6218 | .7538 | 11 | 149 | 458 |
| .75 | .9649 | .5584 | .7074 | 8 | 174 | 530 |
| .80 | .9796 | .4873 | .6508 | 4 | 202 | 610 |
| .85 | .9810 | .3934 | .5616 | 3 | 239 | 720 |
| .90 | .9845 | .3223 | .4857 | 2 | 267 | 803 |
| .95 | 1.0000 | .1827 | .3090 | 0 | 322 | 966 |

The threshold 0.30 reduced assumed cost by 27.73% relative to 0.50. The threshold applies to an uncalibrated model score. Parameter and threshold selection reuse the same training folds; their validation values are exploratory and may be optimistic.

## 5. Holdout evaluation and robustness

| Scenario | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | .9450 | .7705 | .9307 | .8430 | .9837 | 49 |
| Random 5% missing | .9371 | .7563 | .8911 | .8182 | .9750 | 62 |
| Noise (10% of training std) | .9292 | .7059 | .9505 | .8101 | .9771 | 55 |
| Usage shift (-30%) | .9308 | .7209 | .9208 | .8087 | .9736 | 60 |

Holdout confusion matrix at threshold 0.30: TN 507, FP 28, FN 7, TP 94. All perturbations used copies of the test inputs, seed 42, and unchanged labels. No inference exception occurred. Missing values increased missed departures, and noise increased false alerts. The simulated shift and missingness are illustrative and need not match real operational changes. The holdout was used for an earlier evaluation and the scratch equivalence check, so it is not a never-seen final test. No later model setting was selected based on the holdout metrics.

## 6. Error and feature sensitivity

All seven false negatives had no recorded complaints. Mean seconds of use was 1,601.43 for false negatives, 1,022.71 for false positives and 4,420.36 across all test records. Row 76 scored .035 despite actual churn. Row 1138 scored .935 despite staying.

| Training-only comparison | Inputs | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| All | 12 | .8916 | .8476 | .8678 | .9874 |
| Without Status | 11 | .8556 | .7711 | .8094 | .9817 |
| Without Customer Value | 11 | .8930 | .8571 | .8740 | .9888 |
| Without both | 10 | .8695 | .7854 | .8233 | .9833 |

The deployed 12-input model is fixed; the small improvement without Customer Value is a candidate for a future, independently validated model. Feature importance/sensitivity alone does not establish leakage. The source states that inputs cover months 1–9 and labels month 12. A real deployment must confirm that status and derived value are actually available at decision time.
