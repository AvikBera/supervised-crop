# 🌾 Crop Yield Prediction Using Machine Learning

A machine learning-based regression system that predicts crop yield from agricultural and environmental data, built to support informed crop production planning and resource management.

## 📋 Overview

This project uses **Random Forest Regression** to estimate crop yield from relevant agricultural, environmental, and production-related features. The workflow covers data preprocessing, exploratory data analysis, feature selection, model training, and evaluation using standard regression metrics.

### Key Features
- ✅ Predicts crop yield as a continuous value (regression, not classification)
- ✅ Single, focused algorithm: Random Forest Regressor (`n_estimators=200`)
- ✅ Full pipeline: cleaning, EDA, feature analysis, training, evaluation
- ✅ Evaluated with MAE, MSE, RMSE, and R²

## 📊 Dataset

### Source
[Crop Yield Dataset — Mendeley Data](https://data.mendeley.com/datasets/ncw2vbcgnk/2/files/ba60b476-72a4-4042-b7a8-520c0ae719ca)

### Dataset Statistics
- **Total Samples:** 19,689 rows (0 missing values, 0 duplicates)
- **Total Columns:** 10 (9 input columns + 1 target column `Yield`)
- **Features Used for Training:** 8 (`Production` is excluded to prevent target leakage)
- **Train–Test Split:** 80% Training (15,751 samples) / 20% Testing (3,938 samples) (`random_state=42`)

### Features Description

| Feature | Description | Range / Type |
|---------|-------------|--------------|
| `Crop` | Name of the crop cultivated | Categorical — 55 unique classes (Label Encoded) |
| `Crop_Year` | Year of cultivation | Integer (`1997` – `2020`) |
| `Season` | Cropping season (Autumn, Kharif, Rabi, Summer, Whole Year, Winter) | Categorical — 6 unique classes (Label Encoded) |
| `State` | Indian state where the crop is grown | Categorical — 30 unique classes (Label Encoded) |
| `Area` | Cultivated land area | Float (`0.5` – `50,808,100.0`) |
| `Production` | Total crop production *(excluded from model training to prevent target leakage)* | Integer (`0` – `6,326,000,000`) |
| `Annual_Rainfall` | Annual rainfall received | Float (`301.3` – `6,552.7`) |
| `Fertilizer` | Total fertilizer used | Float (`54.17` – `4,835,406,877.0`) |
| `Pesticide` | Total pesticide used | Float (`0.09` – `15,750,511.0`) |
| **`Yield`** | **Target variable — crop yield** | **Float (`0.0` – `21,105.0`)** |

## 🤖 Algorithm Used

| Algorithm | Description | Scaling Required |
|-----------|-------------|-------------------|
| **Random Forest Regression** | Ensemble of 200 decision trees averaged to predict a continuous yield value | ❌ No |

### Why Random Forest?
Handles non-linear relationships between environmental/agricultural factors and yield, is robust to outliers and missing data, and provides feature importance scores to identify which factors matter most for yield estimation.

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| MAE    | 10.0152 |
| MSE    | 16590.0561 |
| RMSE   | 128.8024 |
| R²     | 0.9793 |

## 👥 Team
- Danish Sharma — 2026010027
- Avik Bera — 2026010021
- Subgroup: 1MCA1

## 🎯 Project Objective
To build and evaluate a Random Forest Regression model for predicting crop yield from the dataset above, and to identify the factors most relevant to yield estimation.