# Credit Default Risk Modeling

An end-to-end machine learning project for predicting whether a credit card customer will default on their payment next month.

## Overview
This project builds and evaluates a supervised learning pipeline on the **UCI Credit Card Default** dataset. The goal is to predict the binary target `default.payment.next.month` using customer demographics, credit limits, bill amounts, payment history, and recent repayment behavior.

I approached this as a practical risk modeling problem: not just fitting models, but making thoughtful choices around **class imbalance**, **feature engineering**, **model selection**, **hyperparameter tuning**, and **interpretability**.

## Why this project matters
Default prediction is a real business problem with direct implications for:
- credit risk assessment
- lending decisions
- portfolio monitoring
- customer-level intervention strategies

A strong solution needs more than good accuracy. In an imbalanced classification setting like this one, it also needs to balance **ranking quality**, **minority-class detection**, and **model explainability**.

## Dataset
- **Source:** UCI Credit Card Default dataset
- **Size:** 30,000 records
- **Target:** `default.payment.next.month`
- **Problem type:** Binary classification

The dataset includes:
- demographic variables such as age, education, and marital status
- credit limit information
- six months of repayment status
- six months of bill statement amounts
- six months of payment amounts

## What I built
This notebook implements a full machine learning workflow:

1. **Exploratory data analysis** to understand distributions, imbalance, and feature behavior
2. **Feature engineering** to improve the predictive signal
3. **Preprocessing pipelines** with `ColumnTransformer`
4. **Baseline modeling** with `DummyClassifier`
5. **Model comparison** across linear and non-linear methods
6. **Hyperparameter optimization** with `RandomizedSearchCV`
7. **Feature selection experiments**
8. **Model interpretation** with permutation importance and SHAP
9. **Final evaluation on a held-out test set**

## Feature engineering highlights
A few examples of project-specific feature work:
- Created **monthly credit utilization features** using `BILL_AMT / LIMIT_BAL`
- Cleaned `EDUCATION` codes by consolidating ambiguous categories
- Explicitly **dropped `SEX`** from the modeling pipeline for ethical reasons
- Treated repayment-status variables as numeric behavioral signals rather than naively one-hot encoding them

## Modeling approach
I compared several models and evaluated them using cross-validation:
- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- HistGradientBoostingClassifier

Because the dataset is imbalanced, I prioritized:
- **ROC-AUC** as the main selection metric
- **F1-score** as a secondary metric for threshold-based minority-class performance

## Final results
### Selected final model
**Optimized Random Forest**

### Test-set performance
- **ROC-AUC:** 0.783
- **F1-score:** 0.532

### Cross-validation performance of the final model
- **ROC-AUC:** 0.782 ± 0.007
- **F1-score:** 0.546 ± 0.014
- **Precision:** 0.501 ± 0.017
- **Recall:** 0.599 ± 0.010
- **Accuracy:** 0.777 ± 0.009

### Key modeling insight
Although **HistGradientBoosting** achieved the strongest validation ROC-AUC, I selected **Random Forest** as the final model because it gave the best **F1 / recall trade-off** for identifying the minority default class.

## Interpretability findings
To understand what the model was learning, I used:
- **Permutation importance** for global feature importance
- **SHAP waterfall plots** for individual prediction explanations

The model relied most heavily on recent repayment behavior, especially:
- `PAY_0`
- `PAY_2`
- `PAY_3`

This is consistent with the business intuition that recent delinquency is one of the strongest indicators of future default risk.

## What this project demonstrates
From an employer perspective, this project highlights my ability to:
- build reproducible ML pipelines using **scikit-learn**
- make metric choices appropriate for **imbalanced classification**
- engineer features from domain context instead of relying only on raw inputs
- compare models with attention to **generalization**, not just headline scores
- tune hyperparameters efficiently and interpret trade-offs in compute cost
- apply explainability tools to make model behavior more transparent
- communicate technical findings in a way that connects back to business impact

## Tech stack
- Python
- pandas
- NumPy
- scikit-learn
- matplotlib / seaborn
- SHAP

## Repository contents
- `hw5.ipynb` — main notebook containing the full workflow and analysis

## Next steps
If I were extending this project further, I would explore:
- threshold tuning to optimize business-specific precision/recall trade-offs
- probability calibration
- cost-sensitive learning
- XGBoost / LightGBM style gradient boosting methods
- fairness analysis across demographic subgroups
- packaging the pipeline into a deployable scoring service

## Takeaway
This project reflects how I approach machine learning work in practice: start with a strong baseline, build careful preprocessing, iterate on features, compare models honestly, and balance performance with interpretability.
