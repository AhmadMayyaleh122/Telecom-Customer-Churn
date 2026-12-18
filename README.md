# Telecom Customer Churn Decision Support System

Data Mining & Machine Learning semester project | Computer Engineering, An-Najah National University

**Team:** Ahmad Khaled Mustafa Miyaleh and Amr Arafat Hannani.

The system helps a telecom retention team prioritize customers for outreach. It uses the first nine months of customer activity to predict churn by month 12. This is a supervised binary classification task (`Churn = 1` means departure; `0` means stay). A false negative misses a retention opportunity; a false positive consumes outreach capacity.

## Results

| Metric | Selected Random Forest |
|---|---:|
| Grouped five-fold CV F1 (default classifier) | 86.78% |
| Validation recall at selected threshold 0.30 | 93.91% |
| Holdout accuracy | 94.50% |
| Holdout precision | 77.05% |
| Holdout recall | 93.07% |
| Holdout F1 | 84.30% |
| Holdout ROC-AUC | 98.37% |

The 636-record holdout produced 507 TN, 28 FP, 7 FN and 94 TP. The selected threshold minimizes an assumed validation cost of `3 × FN + FP` over the tested grid, reducing the validation cost from 220 (0.50) to 159 (0.30). The model score is uncalibrated. An initial version and a scratch KNN equivalence check accessed the same holdout earlier in development. Reported holdout values are therefore a retrospective evaluation and should be confirmed on independent future data.

## Repository contents

| File | Purpose |
|---|---|
| [Machine_Project.ipynb](Machine_Project.ipynb) | Data exploration, grouped split, preprocessing, scratch KNN, model comparisons, tuning, evaluation and model export |
| [app.py](app.py) | Streamlit customer prediction and decision recommendations |
| [rf_churn_model.pkl](rf_churn_model.pkl) | Trained Random Forest, feature names, decision threshold and input schema |
| [requirements.txt](requirements.txt) | Dependencies for the notebook model and local application |
| [DATA_DICTIONARY.md](DATA_DICTIONARY.md) | Original fields, coding and roles |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | Detailed experiment results and limitations |
| [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | Individual contributions and AI assistance disclosure |
| [VERIFICATION.md](VERIFICATION.md) | Requirement coverage, application checks and reproducibility notes |
| [docs/Technical_Report.pdf](docs/Technical_Report.pdf) | Technical report |

## Run the application on Windows

Use Python 3.12 (64-bit). The model was serialized with scikit-learn 1.6.1. Keep the pinned dependencies and use the model artifact from this repository.

```powershell
git clone https://github.com/AhmadMayyaleh122/Telecom-Customer-Churn.git
cd Telecom-Customer-Churn
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. Enter the 12 customer features and select **Analyze Customer**. The score is compared with 0.30. Customers at or above the threshold are flagged for retention outreach. Numeric fields are constrained to training ranges and binary or age codes use a choice list.

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`, followed by `.venv/bin/python -m streamlit run app.py`.

## Reproduce the experiments

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/AhmadMayyaleh122/Telecom-Customer-Churn/blob/main/Machine_Project.ipynb).
2. Execute the cells in order. The first cell downloads the UCI CSV. Most experiments use five-fold grouped stratification and seed 42.
3. The notebook exports the model artifact with its threshold and input schema. Its last cells download the model and dependency list in Colab.
4. Compare the displayed numbers with the experiment log. Exact reproduction assumes compatible library versions and the stable dataset source.

## Dataset and limitations

Iranian Churn, UCI Machine Learning Repository (2020), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). [Dataset information](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset) and [CSV](https://archive.ics.uci.edu/static/public/563/data.csv). The dataset is distributed under CC BY 4.0.

There are 3,150 records and 13 original inputs. Age Group was removed because Age encodes the same grouping, leaving 12. Identical feature vectors are kept in the same split/fold. The model comes from one historical telecom dataset, and the real cost of errors, missing data patterns, availability of operational features and score calibration require validation before production deployment. The study models retention risk and does not measure the causal impact of contacting a customer.

See the technical report and contribution statement for AI-assistance disclosure and experimental scope.
