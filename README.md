# 🧠 Stroke Risk Prediction
### Using Machine Learning Classification Techniques

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-latest-F7931E?style=flat-square&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-1.x-red?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> A data mining project that predicts stroke risk in patients based on demographic and health lifestyle factors using multiple classification algorithms — **Logistic Regression, Decision Tree, Naïve Bayes, Random Forest, and XGBoost**.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Tech Stack](#-tech-stack)

---

## 🔍 Overview

According to the **World Health Organization (WHO)**, stroke is the **second leading cause of death globally**, responsible for approximately 11% of total deaths. Early detection is critical for prevention.

**Business Objective:** Build a predictive model for healthcare professionals and hospitals to identify high-risk stroke patients early — enabling timely intervention and reducing healthcare costs.

**Data Mining Task:** Binary Classification (Stroke: 1 / No Stroke: 0)

**Key Challenge:** Highly imbalanced dataset — far more non-stroke cases than stroke cases — addressed using **SMOTE** oversampling.

---

## 📦 Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle - Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |
| **Total Records** | 5,110 patients |
| **Features** | 12 attributes |
| **Target** | `stroke` (0 = No Stroke, 1 = Stroke) |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| `id` | Integer | Unique patient identifier |
| `gender` | Categorical | Male / Female / Other |
| `age` | Continuous | Patient age |
| `hypertension` | Binary | 0 = No, 1 = Yes |
| `heart_disease` | Binary | 0 = No, 1 = Yes |
| `ever_married` | Categorical | Yes / No |
| `work_type` | Categorical | Children / Govt / Private / Self-employed / Never worked |
| `Residence_type` | Categorical | Rural / Urban |
| `avg_glucose_level` | Continuous | Average blood glucose level (mg/dL) |
| `bmi` | Continuous | Body Mass Index |
| `smoking_status` | Categorical | Formerly smoked / Never smoked / Smokes / Unknown |
| `stroke` ⭐ | **Target** | 0 = No Stroke, 1 = Stroke |

---

## 🧪 Methodology

### 1. Data Cleaning
- Detected and imputed **201 missing values** in `bmi` column using **median imputation**

### 2. Data Transformation
- **Label Encoding:** Converted categorical variables (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`) to numerical values

### 3. Data Discretization

| Column | Categories |
|---|---|
| `age` | Children (0–18), Adults (19–60), Elderly (>60) |
| `avg_glucose_level` | Normal (<100), Pre-Diabetes (100–125), Diabetes (≥126) |
| `bmi` | Underweight (<18.5), Normal (18.5–24.9), Overweight (25–29.9), Obese (≥30) |

### 4. Handling Class Imbalance
- Applied **SMOTE** (Synthetic Minority Over-sampling Technique) to balance stroke vs. non-stroke cases
- Before SMOTE: ~95% non-stroke / ~5% stroke
- After SMOTE: balanced 50/50 distribution

### 5. Feature Selection Methods

| Method | Description |
|---|---|
| **Chi-Squared (Chi2)** | Measures association strength between features and target |
| **SFS Forward** | Greedily adds features that improve model performance |
| **SFS Backward** | Starts with all features, removes least impactful ones |

### 6. Classification Models

```
├── Logistic Regression      — Baseline probabilistic classifier
├── Decision Tree            — Rule-based interpretable classifier
├── Naïve Bayes             — Probabilistic Bayesian classifier
├── Random Forest ⭐         — Ensemble of decision trees (best performer)
└── XGBoost                  — Gradient boosting ensemble method
```

---

## 📊 Results

### Baseline Performance (Before SMOTE)

| Algorithm | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.95 | 0.90 | 0.95 | 0.93 |
| Decision Tree | 0.91 | 0.91 | 0.91 | 0.91 |
| **Random Forest** | **0.95** | **0.90** | **0.95** | **0.93** |
| Naïve Bayes | 0.86 | 0.93 | 0.86 | 0.89 |
| XGBoost | 0.94 | 0.91 | 0.94 | 0.92 |

### After SMOTE (Resampled Data)

| Algorithm | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** ⭐ | **0.94** | **0.95** | **0.94** | **0.94** |
| Decision Tree | 0.89 | 0.89 | 0.89 | 0.89 |
| Logistic Regression | 0.84 | 0.85 | 0.84 | 0.84 |
| Naïve Bayes | 0.83 | 0.83 | 0.83 | 0.83 |
| XGBoost | 0.80 | 0.85 | 0.80 | 0.79 |

### 🏆 Best Performer: Random Forest (94% Accuracy)

### Feature Selection Impact

| Scenario | Best Algorithm | Best Accuracy |
|---|---|---|
| Original Data + Chi2 | All (except NB) | 0.95 |
| Original Data + SFS Forward | Decision Tree / RF / XGBoost | **1.00** |
| Original Data + SFS Backward | Decision Tree / RF / XGBoost | **1.00** |
| Resampled + Chi2 | Random Forest / XGBoost | 0.95 |
| Resampled + SFS Forward | Decision Tree / RF | **1.00** |
| Resampled + SFS Backward | Decision Tree / RF | **1.00** |

---

## 🔑 Key Insights

Based on model analysis and feature selection, the most significant **stroke risk factors** are:

```
1. 🎂 Age          — Older patients have significantly higher stroke risk
2. ♂️ Gender       — Males tend to have higher risk than females
3. ❤️ Heart Disease — Strong predictor across all models
4. 💉 Hypertension  — High blood pressure significantly increases risk
5. 🩸 Glucose Level — High blood sugar correlates with stroke probability
6. 🚬 Smoking       — Smoking history increases risk significantly
7. ⚖️ BMI           — Overweight/obesity linked to higher risk
```

---

## 📁 Project Structure

```
stroke-prediction/
│
├── data/
│   ├── healthcare-dataset-stroke-data.csv
│   └── processed/
│       ├── before_smote.csv
│       └── after_smote.csv
│
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Classification_Before_SMOTE.ipynb
│   ├── 03_Classification_After_SMOTE.ipynb
│   └── 04_Feature_Selection.ipynb
│
├── src/
│   ├── preprocessing.py       # Data cleaning, encoding, discretization
│   ├── smote_resampling.py    # SMOTE balancing
│   ├── feature_selection.py   # Chi2, SFS Forward/Backward
│   └── models.py              # All classifier implementations
│
├── results/
│   ├── confusion_matrices/
│   └── classification_reports/
│
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install scikit-learn imbalanced-learn xgboost pandas numpy matplotlib seaborn
```

### Run on Google Colab

| Version | Link |
|---|---|
| Before SMOTE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1N9AXZcqIqVQ2wD5UV7jJqZlLtXTDDHdr?usp=sharing) |
| After SMOTE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14dY651wjATO_bl8CAdJBQuZE9yWuTIW?usp=sharing) |

### Local Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/stroke-prediction.git
cd stroke-prediction

# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python src/run_pipeline.py
```

---

## 🛠 Tech Stack

- **Language:** Python 3.8+
- **ML Libraries:** Scikit-learn, XGBoost
- **Imbalanced Data:** imbalanced-learn (SMOTE)
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Notebook:** Google Colab

---

## 📄 License

This project is for academic purposes. Dataset sourced from [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

---

<p align="center">Made with ❤️ for Data Mining Course · UMM 2024</p>
