# 🩺 Diabetes-Predictor-AI using Machine Learning

A multi-class classification system that predicts Diabetes Risk (Low / Prediabetes / High) using clinical and lifestyle data.

Built with Scikit-learn and deployed using Streamlit.

---

## 📊 Problem Statement

The goal of this project is to build a robust machine learning model that can classify patients into different diabetes risk categories using structured health data.

---

## 🗂 Dataset

- Source: Kaggle Diabetes Risk Dataset
- Features include:
  - BMI
  - Blood Pressure
  - Fasting Glucose Level
  - Insulin Level
  - HbA1c Level
  - Cholesterol Level
  - Triglycerides Level
  - Age
  - Physical Activity Level
  - Sleep Hours
  - Stress Level
  - Daily Calorie Intake
  - Sugar Intake
  - Waist Circumference
  - Family History of Diabetes
  - Gender
  - etc.

Target Variable:
- `Low`
- `Prediabetes`
- `High`

---

## ⚙️ Machine Learning Workflow

### ✅ 1. Data Preprocessing
- Train-test split (80/20)
- Prevented data leakage
- ColumnTransformer used for:
  - StandardScaler (Numerical Features)
  - OneHotEncoder (Categorical Features)

### ✅ 2. Model Training
Compared:
- Logistic Regression
- Support Vector Machine (SVM)

### ✅ 3. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score (Weighted)
- Confusion Matrix
- 5-Fold Cross-Validation

---

## 📈 Results

### Logistic Regression
- Accuracy: ~96–97%
- Weighted F1 Score: ~0.97
- Cross-Validation Mean: ~0.97
- Stable performance across folds

### Support Vector Machine
- Accuracy: ~94–96%
- Weighted F1 Score: ~0.96
- Slightly higher variance than Logistic Regression

Logistic Regression selected for deployment due to:
- Better stability
- Lower variance
- Simpler and interpretable model

---

## 🚀 Deployment

The final model was deployed using:

- Streamlit (Interactive Web UI)
- Saved using Joblib
- Integrated full preprocessing + model inside a Pipeline

Run locally:

```bash
streamlit run app.py
