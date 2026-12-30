# Customer Churn Analysis using Logistic Regression

Predicting which telecom customers are about to leave, explaining why, and choosing a decision threshold based on business cost rather than the default 0.5.

## Results (1,409 unseen customers)

**ROC-AUC: 0.846**

| Threshold | Accuracy | Precision | Recall | F1 | Cost per customer* |
|---|---|---|---|---|---|
| 0.50 (default) | 0.803 | 0.668 | 0.516 | 0.582 | 0.710 |
| 0.29 (Youden) | 0.757 | 0.528 | 0.775 | 0.628 | 0.482 |
| **0.17 (lowest cost)** | **0.677** | **0.446** | **0.901** | **0.597** | **0.428** |

*A missed churner is assumed to cost 5 times as much as an unnecessary retention offer.

- **Raises churn:** fibre optic service, the first 6 months, electronic check payments
- **Lowers churn:** one- and two-year contracts, long tenure, online security
- 42.7% of month-to-month customers leave, against 2.8% on two-year contracts

![ROC and threshold](images/roc_and_threshold.png)
![Churn drivers](images/churn_drivers.png)

## Workflow

1. **Data merge and cleaning** – three tables joined on `customerID`, hidden blanks in `TotalCharges` fixed
2. **EDA** – churn rate across demographics, account and services
3. **Train/test split** – 80/20, stratified
4. **Feature engineering** – redundant billing columns removed (VIF 859), new-customer flag and bill-change feature added
5. **Training** – logistic regression against a dummy baseline
6. **Tuning** – regularisation by grid search, threshold on out-of-fold predictions
7. **Evaluation** – ROC, confusion matrices, cost, odds ratios

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/customer_churn_analysis.ipynb
```

## Structure

```
data/          churn, customer and internet tables, plus the data dictionary
notebooks/     the full analysis, with outputs
images/        figures used in this README
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn
