# Customer Churn Prediction

`churn_prediction.ipynb` is the main file in this repository. It contains the full workflow: data loading, cleaning, exploratory analysis, categorical encoding, a Decision Tree classifier, evaluation, and a train/test distribution-shift investigation. 

## Dataset

The project uses the Kaggle **Customer Churn Dataset** (separate training and testing CSVs):

| File | Rows (after dropping NaN) | Churn rate |
|---|---|---|
| `customer_churn_dataset-training-master.csv` | 440,832 | 56.7% |
| `customer_churn_dataset-testing-master.csv` | 64,374 | 47.4% |

**Features:** Age, Gender, Tenure, Usage Frequency, Support Calls, Payment Delay, Subscription Type, Contract Length, Total Spend, Last Interaction.
**Target:** `Churn` (1 = churned, 0 = stayed). `CustomerID` is dropped as a pure identifier.


## What the notebook does

1. **Load and clean:** drop `CustomerID`, remove the single all-NaN row, check duplicates and value ranges.
2. **Univariate analysis:** quantiles, spike checks, histograms, category proportions.
3. **Churn rate by feature:** category groupings and quintile bins for each numeric column.
4. **Encoding:** ordinal maps for Gender, Subscription Type (Basic < Standard < Premium) and Contract Length (Monthly < Quarterly < Annual).
5. **Export:** encoded train/test frames saved to `data/processed/` (Parquet) for experiments.
6. **Model:** `DecisionTreeClassifier(criterion="gini", max_depth=7, min_samples_leaf=100)`, with a plotted tree.
7. **Evaluation:** accuracy, ROC AUC, precision, recall, F1, confusion matrix on the provided test file.
8. **Shift diagnosis:** adversarial validation (train vs test) plus a pooled, stratified 80/20 re-split for comparison.

## Results

| Setup | Accuracy | ROC AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Train on train file, score on provided test file | 0.5207 | 0.5443 | 0.4970 | 0.9977 | 0.6635 |
| Pooled train + test, stratified 80/20 split | 0.9252 | 0.9473 | 0.8988 | 0.9750 | 0.9353 |