# Customer Churn Prediction System (Week 4 — Final Project)

End-to-end Machine Learning project completed for the **AI/ML Internship (Next Gen Software Hub)**.

## Project Highlights

- **Real-world Dataset:** IBM Telco Customer Churn (7,043 raw → 7,021 unique cleaned records)
- **Modular Source Code (`src/`):** Clean separation of preprocessing/feature engineering (`data_preprocessing.py`), training/evaluation (`train.py`), and single/batch inference (`predict.py`)
- **Winning Model:** Logistic Regression Pipeline (`CV ROC-AUC = 0.8463 ± 0.0175`, Test `ROC-AUC = 0.8398`)
- **OOF Threshold Tuning:** Optimal cutoff **`0.322`** raises **Recall from 50.0% → 72.6%** and **F1-Score from 0.5759 → 0.6257**
- **Interactive UI:** Streamlit web app (`app.py`) with 4 tabs — Single Customer Predictor, Batch CSV Scoring, Model Performance & Insights, and Dataset Explorer

## Folder Structure

```text
week4_final_project/
├── app.py                        # Interactive Streamlit dashboard
├── final_project_notebook.ipynb  # Complete executed notebook (Sections 1–14)
├── PROJECT_REPORT.md             # Formal 15-section final report
├── requirements.txt              # Project dependencies
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py     # Cleaning + 7 engineered features + ColumnTransformer
│   ├── train.py                  # 5-model CV comparison + OOF tuning + exports
│   └── predict.py                # Single & batch prediction system + recommendations
├── data/
│   ├── DATA_SOURCE.md
│   ├── telco_customer_churn.csv
│   └── telco_churn_cleaned.csv
├── models/
│   ├── best_churn_model.joblib
│   ├── model_metadata.json
│   └── model_metrics.csv
├── outputs/                      # 5 generated analytical charts
└── screenshots/                  # Visual snapshots referenced by PROJECT_REPORT.md
```

## Quick Start

```bash
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. (Optional) Re-run training & regenerate models/plots
python -m src.train

# 3. Launch the interactive Streamlit web app
streamlit run app.py
```

## Dataset Source

- **IBM Telco Customer Churn Dataset:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Deliverables Checklist

- [x] Source Code (`src/`)
- [x] Executed Jupyter Notebook (`final_project_notebook.ipynb`)
- [x] Dataset & Source Attribution (`data/`)
- [x] Trained Model (`models/best_churn_model.joblib`)
- [x] `README.md`
- [x] Complete 15-Section Project Report (`PROJECT_REPORT.md`)
- [x] Visual Figures / Screenshots (`outputs/` & `screenshots/`)
- [x] Optional UI Enhancement (`app.py` built with Streamlit)
