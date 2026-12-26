# Customer Churn Prediction System — Project Report

**Internship Program:** AI/ML Internship — **Next Gen Software Hub**  
**Week:** Week 4 Final Project (Task 4: End-to-End Machine Learning Project)

---

## 1. Project Title

**Customer Churn Prediction System — An End-to-End Machine Learning Pipeline & Interactive Streamlit Application**

## 2. Introduction

Subscription-based telecommunications companies rely on recurring monthly revenue. When customers cancel their service (**churn**), businesses lose future income and must spend significantly more on marketing and acquisition to replace them. Modern Machine Learning enables organizations to predict churn *before* it happens by uncovering behavioral patterns in billing, tenure, contracts, and service adoption.

This project implements the full lifecycle of a beginner-friendly, production-structured AI/ML project — from raw CSV exploration and preprocessing (Weeks 1–2) to multi-model training and evaluation (Week 3) and a modular, deployed Streamlit web application (Week 4).

## 3. Problem Statement

Given historical telecom subscriber data (demographics, phone/internet services, contract type, payment method, tenure, and charges), predict whether an active customer will churn (`Yes` = `1`) or stay (`No` = `0`). Because churners represent a minority class (~26.45%), naive accuracy alone is misleading; the system must balance Precision and Recall so retention teams catch at-risk customers without excessive false alarms.

## 4. Objectives

1. Load, validate, and clean the real-world IBM Telco Customer Churn dataset without fabricating synthetic issues.
2. Perform Exploratory Data Analysis (EDA) to identify the strongest risk and retention drivers.
3. Design a modular, leakage-free scikit-learn preprocessing and feature engineering pipeline (`src/data_preprocessing.py`).
4. Train, cross-validate (5-fold stratified), and evaluate 5 ML algorithms using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, and PR-AUC.
5. Tune the classification probability threshold using out-of-fold training predictions to maximize F1-Score.
6. Build a reusable prediction module (`src/predict.py`) and interactive **Streamlit** UI (`app.py`) supporting single-customer prediction, batch CSV scoring, model insights, and dataset exploration.

## 5. Technologies Used

- **Language:** Python 3.14
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`)
- **Model Persistence:** Joblib
- **Web Interface:** Streamlit
- **Development & Documentation:** Jupyter Notebook, Markdown

## 6. Dataset Description

- **Name:** IBM Telco Customer Churn Dataset
- **Source:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Raw Size:** 7,043 rows × 21 columns (970,457 bytes)
- **Target Variable:** `Churn` (`Yes` / `No`; overall cleaned churn rate = **26.45%**)
- **Feature Categories:**
  - *Demographics:* `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - *Services:* `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  - *Account & Billing:* `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`

## 7. Data Preprocessing

Implemented cleanly in `src/data_preprocessing.py` and documented in Week 2 (`PREPROCESSING_DOC.md`):

1. **Whitespace Cleaning:** Stripped leading/trailing whitespace on text columns.
2. **Numeric Coercion & Hidden Missing Values:** Converting `TotalCharges` to float revealed **11 blank string entries**. Every one of those 11 customers had `tenure == 0` (new customers with no completed billing cycle), so they were imputed with `0.0`.
3. **Deduplication:** Checked exact rows (0) and `customerID` (0), then identified and removed **22 duplicate feature profiles** (excluding `customerID`), leaving **7,021 unique customer profiles**.
4. **Category Standardization:** Replaced redundant `"No phone service"` (`MultipleLines`) and `"No internet service"` (6 internet add-ons) labels with `"No"`.
5. **Outlier Verification:** IQR analysis found **0 outliers** across `tenure`, `MonthlyCharges`, and `TotalCharges`.
6. **Feature Engineering (7 added signals):** `TotalServices`, `AvgMonthlySpend`, `ChargePerService`, `IsAutoPay`, `HasProtectionPack`, `TenureGroup`, and `IsNewHighCharge`.
7. **Leakage-Free Encoding & Scaling:** `StandardScaler` (numeric) and `OneHotEncoder(handle_unknown="ignore")` (categorical) are fit inside a scikit-learn `Pipeline` strictly on training splits/folds.

## 8. Exploratory Data Analysis

Key findings surfaced during Weeks 1–2 and summarized in `outputs/01_eda_overview.png`:

- **Contract Duration Is Dominant:** `Month-to-month` subscribers churn at ~42.6%, compared to ~11.3% for `One year` and ~2.8% for `Two year` contracts.
- **Tenure Dynamics:** Customers in their first 0–6 months show the highest churn rates (>50%), while long-tenure subscribers (49–72 months) are highly loyal.
- **Internet & Charges:** `Fiber optic` customers experience notably higher churn than `DSL` or phone-only (`No` internet) subscribers, driven in part by higher `MonthlyCharges`.
- **Payment Method & Support:** `Electronic check` users churn far more frequently than automatic payment users; `OnlineSecurity` and `TechSupport` substantially lower churn.

## 9. Model Development

Data was split **80/20 stratified** (`5,616` train / `1,405` held-out test). Five candidate classification pipelines were trained and evaluated via **5-fold Stratified Cross-Validation** (`ROC-AUC` and `F1`):

1. Logistic Regression
2. Logistic Regression (`class_weight="balanced"`)
3. Decision Tree (`max_depth=6, min_samples_leaf=20`)
4. Random Forest (`n_estimators=300, max_depth=10, min_samples_leaf=5`)
5. Gradient Boosting (`n_estimators=150, learning_rate=0.08, max_depth=3`)

The winning model was selected by highest **CV ROC-AUC**. Then its probability threshold was tuned strictly using **out-of-fold CV predictions** (`cross_val_predict`) on the training set — achieving an optimal F1 cutoff of **`0.322`**.

## 10. Model Evaluation

### Test Set & Cross-Validation Comparison (Default Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | CV ROC-AUC (±Std) | CV F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.8050** | **0.6788** | 0.5000 | 0.5759 | 0.8398 | 0.6427 | **0.8463 (±0.0175)** | 0.5855 |
| Logistic Regression (Balanced) | 0.7374 | 0.5026 | **0.7715** | **0.6087** | 0.8391 | 0.6399 | 0.8462 (±0.0175) | **0.6283** |
| Random Forest | 0.7972 | 0.6605 | 0.4812 | 0.5568 | **0.8417** | **0.6517** | 0.8460 (±0.0167) | 0.5703 |
| Gradient Boosting | 0.7872 | 0.6299 | 0.4758 | 0.5421 | 0.8351 | 0.6375 | 0.8458 (±0.0177) | 0.5775 |
| Decision Tree | 0.7950 | 0.6338 | 0.5349 | 0.5802 | 0.8317 | 0.6110 | 0.8253 (±0.0150) | 0.5195 |

### Selected Model After Out-of-Fold Threshold Tuning (`0.322`)

| Setting | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Default) | 0.500 | 0.8050 | 0.6788 | 0.5000 | 0.5759 | 0.8398 |
| **Logistic Regression (Tuned)** | **0.322** | 0.7701 | 0.5499 | **0.7258** | **0.6257** | 0.8398 |

## 11. Results

- **Logistic Regression** achieved the highest 5-fold CV ROC-AUC (`0.8463 ± 0.0175`), proving that well-engineered tabular features often make linear models competitive with complex ensembles — while remaining fast, calibrated, and highly interpretable.
- **Threshold Tuning Impact:** Lowering the decision cutoff from `0.500` to `0.322` (fit strictly on training OOF probabilities) boosted **Recall from 50.0% → 72.6%** (+22.6 percentage points) and **F1-Score from 0.5759 → 0.6257** (+0.0498).
- **Top Predictive Features:** `tenure`, `Contract_Two year`, `InternetService_No`, `InternetService_Fiber optic`, `Contract_Month-to-month`, `TenureGroup_49-72m`, `HasProtectionPack_Yes`, and `TotalCharges`.

## 12. Screenshots

Generated project visual figures are included under `outputs/` and `screenshots/`:

- **EDA Overview Dashboard:** `screenshots/01_eda_overview.png`
- **Model Metrics Comparison:** `screenshots/02_model_comparison.png`
- **ROC & Precision-Recall Curves:** `screenshots/03_roc_pr_curves.png`
- **Default vs Tuned Confusion Matrices:** `screenshots/04_confusion_matrix_tuned.png`
- **Top 15 Feature Importance:** `screenshots/05_feature_importance.png`

> To launch the interactive Streamlit dashboard locally:
> ```bash
> cd week4_final_project
> streamlit run app.py
> ```

## 13. Challenges Faced

1. **Hidden Missing Values:** Standard `df.isnull().sum()` initially reported zero missing values because blanks in `TotalCharges` were stored as whitespace strings. Explicit string inspection and `pd.to_numeric(..., errors='coerce')` resolved this cleanly.
2. **Duplicate Profiles Across Unique IDs:** Checking `customerID` alone showed 0 duplicates, while excluding `customerID` uncovered 22 identical feature profiles that could introduce subtle train/test leakage.
3. **Class Imbalance:** With only 26.45% churners, the default `0.50` threshold missed half of all churning customers (Recall = 0.50). Applying out-of-fold threshold tuning resolved this cleanly without touching the test set.
4. **Preventing Data Leakage:** All scaling, encoding, and threshold selection were strictly isolated to training data inside scikit-learn pipelines and cross-validation.
5. **Pandas 3.0 Compatibility:** Pandas 3.x uses `str` dtype rather than `object`, so categorical column selectors were written with `select_dtypes(exclude=["number"])` for cross-version reliability.

## 14. Future Improvements

- Add **SHAP** waterfall plots in the Streamlit UI to explain each individual customer's churn risk score.
- Perform **cost-sensitive threshold optimization** using Customer Lifetime Value (CLV) vs retention campaign cost.
- Benchmark gradient boosted tree libraries (**XGBoost**, **LightGBM**, **CatBoost**) with Bayesian hyperparameter tuning (`Optuna`).
- Add automated **data drift detection** and scheduled model retraining pipelines.
- Package the Streamlit application in **Docker** and deploy publicly on Streamlit Community Cloud.

## 15. Conclusion

The **Customer Churn Prediction System** completes every stage of the 4-week AI/ML internship workflow — moving systematically from Python fundamentals and data cleaning to rigorous model comparison, leakage-free threshold tuning, reusable Python modules, and a working interactive Streamlit web application. Retention teams can immediately score individual customers or upload CSV exports to identify high-risk accounts and take targeted preventive action.
