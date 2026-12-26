# Dataset Source Attribution

- **Dataset Name:** IBM Telco Customer Churn Dataset
- **File:** `telco_customer_churn.csv`
- **Source URL:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Upstream Repository:** IBM — Telco Customer Churn on ICP4D (`https://github.com/IBM/telco-customer-churn-on-icp4d`)
- **Size:** 7,043 rows × 21 columns (970,457 bytes)
- **Target Variable:** `Churn` (`Yes` / `No` — whether the customer discontinued service within the last month)

## Column Summary

| Column | Description |
| --- | --- |
| `customerID` | Unique identifier for each customer |
| `gender` | Customer gender (`Female`, `Male`) |
| `SeniorCitizen` | Whether the customer is a senior citizen (`1` = Yes, `0` = No) |
| `Partner` | Whether the customer has a partner (`Yes`, `No`) |
| `Dependents` | Whether the customer has dependents (`Yes`, `No`) |
| `tenure` | Number of months the customer has stayed with the company |
| `PhoneService` | Whether the customer has phone service (`Yes`, `No`) |
| `MultipleLines` | Whether the customer has multiple phone lines |
| `InternetService` | Internet service provider (`DSL`, `Fiber optic`, `No`) |
| `OnlineSecurity` | Whether the customer has online security add-on |
| `OnlineBackup` | Whether the customer has online backup add-on |
| `DeviceProtection` | Whether the customer has device protection add-on |
| `TechSupport` | Whether the customer has tech support add-on |
| `StreamingTV` | Whether the customer has streaming TV add-on |
| `StreamingMovies` | Whether the customer has streaming movies add-on |
| `Contract` | Contract term (`Month-to-month`, `One year`, `Two year`) |
| `PaperlessBilling` | Whether the customer uses paperless billing (`Yes`, `No`) |
| `PaymentMethod` | Customer's payment method |
| `MonthlyCharges` | Amount charged to the customer monthly (USD) |
| `TotalCharges` | Total amount charged to the customer over tenure (USD) |
| `Churn` | Target variable: whether the customer churned (`Yes`, `No`) |

> **Note:** No synthetic corruption was added. The raw CSV contains 11 blank string values in `TotalCharges` (all corresponding to customers with `tenure == 0`) and 22 duplicate feature profiles once `customerID` is excluded.
