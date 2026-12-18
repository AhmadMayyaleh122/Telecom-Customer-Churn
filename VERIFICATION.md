# Submission Verification

## Requirements coverage

| Course requirement | Evidence | Status |
|---|---|---|
| Real dataset, at least 2,000 rows and 10 meaningful input features | 3,150 records, 12 final features, UCI source and dictionary | Complete |
| Define decision, intended user and cost of errors | Retention team, decision threshold and 3:1 illustrative cost | Complete |
| Data quality, imbalance, leakage and outliers | Missing/duplicate checks, skewness plots, grouped split, feature sensitivity | Complete with limitations |
| Fixed group/stratified holdout and train-fold preprocessing | 2,514/636 split, no group overlap, Pipeline | Complete with holdout limitation |
| At least five classifiers with baseline | KNN, SVM, Logistic Regression, Decision Tree, Random Forest, Dummy | Complete |
| KNN or decision tree from scratch | NumPy KNN, 634/636 agreement on same transformed inputs | Implemented; two mismatches noted |
| Raw vs scaled; feature selection/PCA | KNN, SVM, PCA and feature ablations | Complete |
| Hyperparameter tuning and fit diagnosis | 15 Random Forest configurations, 5 folds, train/validation F1 | Complete |
| Confusion matrices, PR/F1/AUC, decision threshold | Six pooled CV matrices, threshold grid and held-out metrics | Complete |
| Robustness | Missing, noise and usage shift experiments | Complete |
| Working Streamlit or Flask interface | app.py and serialized artifact | Complete; local manual checks below |
| Source, dependencies, dictionary, experiment log, report, Git history and contributions | Repository files and linked UCI CSV | Documented |
| AI disclosure and practical defense | CONTRIBUTIONS.md | Disclosure documented; individual defense remains for each student |

## Application verification

The team launched the Streamlit app on Windows with Python 3.12 and manually compared two records against notebook scores. The app read the model and threshold, accepted 12 inputs, classified the inputs and showed the appropriate outreach recommendation.

| Case | Original notebook row | Score expected | Score observed | Classification |
|---|---:|---:|---:|---|
| A | 76 | 0.035 | 0.035 | Stay |
| B | 1138 | 0.935 | 0.935 | Churn |

These cases demonstrate inference parity. Their actual labels are the opposite of the model's predictions, and both are documented examples of model errors. A displayed score is not a calibrated probability. The original case B initially produced a different result when a complaint flag was entered incorrectly and the display rounded the customer value; after correcting the inputs and using three-decimal customer value entry, the score matched.

## Reproducibility and limitations

The saved notebook contains 25 cells, all recorded output cells checked for recorded errors. The source link is stable, the split and relevant random models use seed 42 and dependencies for the trained model are pinned. Streamlit is specified by a compatible version range. The environment was manually run on Windows Python 3.12. This documentation review inspected the repository, notebook saved outputs and screenshots of the local application; a full independent retraining and a clean-machine execution have not been performed in this review.

The earlier model and the scratch equivalence check accessed the final holdout before the revised threshold evaluation. Consequently, the holdout remains fixed and group-separated but cannot be represented as untouched. Confirm the final system using a new independently collected dataset or a fresh outer evaluation protocol. The two scratch KNN mismatches, group ambiguity, hypothetical cost, uncalibrated scores and operational feature availability are reported in the technical report.

## Submission checklist

- [x] Notebook, app, model, dependency list and Git history.
- [x] Data dictionary, experiment log, contribution statement and technical report.
- [x] Recorded local app inference-parity checks.
- [ ] Students confirm names, contributions and AI disclosure.
- [ ] Students submit the final report copy with their student numbers and demonstrate the app and notebook during individual defense.
