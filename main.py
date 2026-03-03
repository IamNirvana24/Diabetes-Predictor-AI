from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load model & encoder
model = joblib.load("diabetes_pipeline.pkl")
le = joblib.load("label_encoder.pkl")

app = FastAPI()

# Define input schema
class PatientData(BaseModel):
    bmi: float
    blood_pressure: float
    fasting_glucose_level: float
    insulin_level: float
    HbA1c_level: float
    cholesterol_level: float
    triglycerides_level: float
    gender: str
    family_history_diabetes: str
    physical_activity_level: str

@app.post("/predict")
def predict(data: PatientData):
    
    input_df = pd.DataFrame([data.dict()])
    
    prediction = model.predict(input_df)
    result = le.inverse_transform(prediction)
    
    return {"Predicted Diabetes Risk": result[0]}