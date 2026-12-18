# Data Dictionary

Source: [Iranian Churn (UCI)](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). The feature window covers months 1–9, and the target describes departure by month 12. Field names below preserve the original CSV spacing. All 3,150 records had non-null values in every field in the observed run.

| Original CSV field | Type | Meaning / observed coding | Final model |
|---|---|---|---|
| `Call  Failure` | Integer count | Number of failed calls | Input |
| `Complains` | Binary | 0 = no complaint, 1 = complaint | Input |
| `Subscription  Length` | Integer | Length of subscription, in months as described by the dataset literature | Input |
| `Charge  Amount` | Ordinal integer | Encoded charge level, observed 0–10. Monetary units and exact level boundaries are not specified in the CSV | Input |
| `Seconds of Use` | Integer count | Total call usage in seconds | Input |
| `Frequency of use` | Integer count | Call usage frequency | Input |
| `Frequency of SMS` | Integer count | SMS usage frequency | Input |
| `Distinct Called Numbers` | Integer count | Number of distinct called numbers | Input |
| `Age Group` | Ordinal code | 1, 2, 3, 4, 5; one-to-one with Age values 15, 25, 30, 45, 55 in these records | Excluded |
| `Tariff Plan` | Category code | 1 or 2, representing two service-plan categories. Retain the source codes | Input |
| `Status` | Binary code | 1 or 2, representing customer status. Operational meaning and availability must be confirmed with a provider before deployment | Input |
| `Age` | Integer / grouped age value | Observed 15, 25, 30, 45, 55; mirrors Age Group | Input |
| `Customer Value` | Continuous | Dataset-provided customer value score. Calculation and scale require provider confirmation | Input |
| `Churn` | Binary target | 0 = stayed, 1 = left | Target only |

## Preparation

Age Group is excluded, and Churn is separated from all features. No records were deleted as duplicates. The group ID is derived from the 12 original feature values, so repeated feature vectors are kept together in every split. Numeric model inputs are scaled inside cross-validation pipelines for KNN, SVM and logistic regression. The three binary fields are passed through unchanged. The selected Random Forest uses the original numeric codes and no scaling. The application schema is derived from training-only minima, maxima, medians and observed categorical values.

## Data quality

- 2,655 stay records and 495 churn records (15.71%).
- 300 additional complete duplicate rows, 162 repeated-feature groups and 14 groups with conflicting target labels. With no customer ID, duplicates cannot be verified as repeated customers.
- Selected usage fields were inspected with histograms, boxplots and skewness. Extreme values were retained, as legitimate high usage is plausible.
- Charge Amount includes seven records with code 10. Keep the observed values and document the coding discrepancy.
