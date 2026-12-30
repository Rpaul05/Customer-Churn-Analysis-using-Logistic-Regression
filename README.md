# 📉 Customer Churn Prediction Using Logistic Regression

A machine learning project focused on identifying telecom customers who are likely to discontinue their services using **Logistic Regression**.

The project explores customer behaviour, identifies important churn indicators, and develops a classification model with a business-oriented decision threshold. Instead of relying only on the default classification threshold of 0.5, different thresholds are evaluated using business cost to improve churn detection.

## 📌 Project Overview

Customer churn is an important challenge for telecommunications companies, as retaining existing customers is often more cost-effective than acquiring new ones.

This project uses customer demographics, account information, and subscribed services to predict the likelihood of a customer leaving the company.

The main objectives are:

- Identify customers who are likely to churn.
- Understand the factors influencing customer churn.
- Build and evaluate a Logistic Regression classification model.
- Optimize the classification threshold based on business costs.
- Interpret model predictions using feature effects and odds ratios.

## 📊 Model Performance

The final model was evaluated on **1,409 previously unseen customers**.

**ROC-AUC Score: 0.846**

### Threshold Comparison

| Decision Threshold | Accuracy | Precision | Recall | F1-Score | Cost per Customer |
|:---|---:|---:|---:|---:|---:|
| 0.50 (Default) | 0.803 | 0.668 | 0.516 | 0.582 | 0.710 |
| 0.29 (Youden) | 0.757 | 0.528 | 0.775 | 0.628 | 0.482 |
| **0.17 (Lowest Cost)** | **0.677** | **0.446** | **0.901** | **0.597** | **0.428** |

The threshold of **0.17** produces the lowest estimated business cost per customer by identifying more potential churners, although this comes at the expense of lower accuracy and precision.

### Business Cost Assumption

The threshold optimization uses the following cost assumption:

- Missing a customer who actually churns costs **5 times more** than making an unnecessary retention offer.
- A false negative represents a missed churn opportunity.
- A false positive represents an unnecessary retention offer.

This approach prioritizes customer retention rather than maximizing accuracy alone.

## 🔍 Key Churn Insights

The analysis highlights several factors associated with customer churn.

### Factors Associated with Higher Churn

- Fibre optic internet service.
- Customers within their first six months of tenure.
- Electronic check payment method.
- Month-to-month subscription arrangements.

### Factors Associated with Lower Churn

- One-year and two-year contracts.
- Longer customer tenure.
- Online security services.

### Contract-Based Churn Comparison

| Contract Type | Churn Rate |
|:---|---:|
| Month-to-Month | 42.7% |
| Two-Year Contract | 2.8% |

The substantial difference suggests that customers with longer-term contracts are considerably less likely to leave than customers with month-to-month subscriptions.

## 📈 Visualizations

The following visualizations provide insights into model performance and the major factors associated with customer churn.

### ROC Curve and Threshold Analysis

![ROC Curve and Threshold Analysis](images/roc_and_threshold.png)

### Important Churn Drivers

![Customer Churn Drivers](images/churn_drivers.png)

## ⚙️ Project Workflow

The project follows a structured machine learning pipeline.

1. **Data Integration and Cleaning:** Combining three datasets using `customerID` and handling missing or hidden blank values in `TotalCharges`.
2. **Exploratory Data Analysis (EDA):** Investigating churn patterns across customer demographics, account details, and subscribed services.
3. **Data Splitting:** Dividing the dataset into training and testing sets using an 80:20 ratio with stratification.
4. **Feature Engineering:** Removing redundant billing variables due to multicollinearity (VIF = 859), creating a new-customer indicator, and introducing a bill-change feature.
5. **Model Development:** Training Logistic Regression and comparing its performance against a dummy classification baseline.
6. **Hyperparameter Optimization:** Applying grid search to tune regularization parameters.
7. **Threshold Optimization:** Evaluating classification thresholds using out-of-fold predictions, including Youden's index and business cost.
8. **Model Evaluation:** Assessing performance through ROC curves, confusion matrices, precision, recall, F1-score, cost analysis, and odds ratios.

## 🛠️ Technologies Used

| Technology | Purpose |
|:---|:---|
| Python | Programming language |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model training, preprocessing, and evaluation |
| Jupyter Notebook | Interactive development and analysis |

## 📁 Project Structure

```text
Customer-Churn-Analysis-using-Logistic-Regression/
│
├── data/
│   ├── customer_churn.csv
│   ├── customer_demographics.csv
│   ├── customer_services.csv
│   └── data_dictionary.csv
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── images/
│   ├── roc_and_threshold.png
│   └── churn_drivers.png
│
├── requirements.txt
│
└── README.md
