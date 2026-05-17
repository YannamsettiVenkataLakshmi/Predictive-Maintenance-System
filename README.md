# Predictive Maintenance System using Machine Learning

## Overview

This project develops an end-to-end Predictive Maintenance System using the NASA CMAPSS turbofan engine dataset. The objective is to predict Remaining Useful Life (RUL) of aircraft engines using multivariate sensor data and estimate engine health for proactive maintenance.

The project applies feature engineering techniques to capture degradation behavior over time and compares multiple machine learning models for RUL prediction.

A Streamlit application was also developed for deployment, allowing users to upload engine sensor files and obtain engine-wise health predictions.

---

## Problem Statement

Traditional maintenance approaches either:

* Replace components too early (high cost)
* Replace components too late (risk of failure)

Predictive maintenance aims to estimate equipment condition and Remaining Useful Life before failure occurs.

---

## Dataset

NASA CMAPSS Turbofan Engine Degradation Simulation Dataset

Files used:

* train_FD001.txt → Engine run-to-failure data
* test_FD001.txt → Unseen engine data
* RUL_FD001.txt → Actual RUL values for test engines

Dataset contains:

* Engine ID
* Cycle number
* Operational settings
* Sensor measurements

---

## Workflow

Raw Sensor Data
↓
Data Preprocessing
↓
Feature Engineering
↓
Scaling
↓
GroupShuffleSplit
↓
Model Training
↓
Hyperparameter Tuning
↓
Model Evaluation
↓
Model Saving
↓
Streamlit Deployment

---

## Feature Engineering

To capture temporal degradation patterns, the following features were created:

### Moving Average Features

* Smooth noisy sensor values
* Capture recent behavior trends
* Window size = 5 cycles

### Lag Features

* Store previous cycle values
* Preserve historical information

Example:

sensor9_lag1 = sensor value from previous cycle

### Trend Features

* Measure change between current and previous cycles

Example:

sensor9_diff = current value − previous value

---

## Models Used

1. Random Forest Regressor
2. LightGBM Regressor

Hyperparameter tuning was performed and models were compared.

Final selected model:

LightGBM Regressor

Reason:

* Lower error values
* Better R² score
* Faster training

---

## Evaluation Metrics

Regression metrics used:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

Best LightGBM performance:

* MAE ≈ 24.46
* RMSE ≈ 34.03
* R² ≈ 0.73

---

## Deployment

The trained model was saved using Joblib.

A Streamlit application allows:

* Uploading engine sensor files
* Predicting Remaining Useful Life
* Generating health scores
* Displaying engine-wise status

Health Score:

Health Score = (Predicted RUL / Maximum RUL) × 100

Status categories:

* Healthy → Score > 60
* Needs Attention → 30–60
* Critical → ≤30

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* LightGBM
* Joblib
* Streamlit
* Google Colab
* Ngrok

---

## Future Improvements

* Deep learning models (LSTM/GRU)
* Real-time sensor integration
* Explainability using SHAP
* Dashboard visualization enhancements
* Fleet-wide monitoring system

---

## Project Conclusion

An end-to-end predictive maintenance pipeline was successfully developed using machine learning techniques. The system predicts engine Remaining Useful Life and converts predictions into interpretable health scores. Such systems can reduce downtime, prevent failures, and support proactive maintenance decisions.
