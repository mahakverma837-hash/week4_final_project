"""Data cleaning, feature engineering, and preprocessing pipeline for Telco Churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

SERVICE_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

RAW_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices",
    "AvgMonthlySpend",
    "ChargePerService",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "IsAutoPay",
    "HasProtectionPack",
    "TenureGroup",
    "IsNewHighCharge",
]


def clean_raw_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean raw Telco Customer Churn data consistently for training and inference.

    Steps:
    - Trim whitespace across string columns.
    - Convert TotalCharges to float; impute hidden blanks (tenure == 0) with 0.0.
    - Standardize redundant 'No phone service' / 'No internet service' labels to 'No'.
    - Optionally remove exact rows and duplicate feature profiles (training only).
    """
    cleaned = df.copy()

    for col in cleaned.select_dtypes(exclude=["number"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0.0)

    if "MultipleLines" in cleaned.columns:
        cleaned["MultipleLines"] = cleaned["MultipleLines"].replace({"No phone service": "No"})

    for col in SERVICE_ADDON_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace({"No internet service": "No"})

    if drop_duplicates:
        subset_cols = [c for c in cleaned.columns if c != ID_COLUMN]
        cleaned = (
            cleaned.drop_duplicates()
            .drop_duplicates(subset=subset_cols, keep="first")
            .reset_index(drop=True)
        )

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-informed features that improve churn prediction signal."""
    out = df.copy()

    # Keep SeniorCitizen as string category ('0'/'1') for uniform OneHotEncoder handling
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int).astype(str)

    # Count total active subscribed services (phone + internet + add-ons)
    active_phone = (out["PhoneService"] == "Yes").astype(int)
    active_internet = (out["InternetService"] != "No").astype(int)
    active_addons = sum((out[col] == "Yes").astype(int) for col in SERVICE_ADDON_COLUMNS)
    out["TotalServices"] = active_phone + active_internet + active_addons

    # Average historical monthly spend (avoids division by zero when tenure == 0)
    out["AvgMonthlySpend"] = np.where(
        out["tenure"] > 0,
        out["TotalCharges"] / out["tenure"],
        out["MonthlyCharges"],
    ).round(2)

    # Monthly cost per active service (proxy for perceived value)
    out["ChargePerService"] = (
        out["MonthlyCharges"] / np.maximum(out["TotalServices"], 1)
    ).round(2)

    # Automatic payment indicator
    out["IsAutoPay"] = np.where(
        out["PaymentMethod"].str.contains("automatic", case=False, na=False), "Yes", "No"
    )

    # Whether customer subscribes to at least one support/security protection add-on
    out["HasProtectionPack"] = np.where(
        (out["OnlineSecurity"] == "Yes") | (out["TechSupport"] == "Yes"), "Yes", "No"
    )

    # Tenure bucket
    out["TenureGroup"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    # New customer paying relatively high monthly fees
    out["IsNewHighCharge"] = np.where(
        (out["tenure"] <= 12) & (out["MonthlyCharges"] >= 70.0), "Yes", "No"
    )

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for scaling and one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
