import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("diabetes_pipeline.pkl")
le = joblib.load("label_encoder.pkl")

st.title("Diabetes Risk Prediction")

# Load dataset just to get structure (optional but safe)
df = pd.read_csv("diabetes_risk_dataset.csv")
X_columns = df.drop("diabetes_risk_category", axis=1).columns

input_data = {}

st.subheader("Enter Patient Details")

for col in X_columns:
    
    if df[col].dtype == "object":
        # Categorical
        input_data[col] = st.selectbox(
            f"{col}",
            options=df[col].unique()
        )
    else:
        # Numerical
        input_data[col] = st.number_input(
            f"{col}",
            value=float(df[col].mean())
        )

if st.button("Predict"):
    
    input_df = pd.DataFrame([input_data])
    
    prediction = model.predict(input_df)
    result = le.inverse_transform(prediction)
    
    st.success(f"Predicted Diabetes Risk: {result[0]}")