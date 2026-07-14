from fastapi import FastAPI
from pydantic import BaseModel
from src.prediction import predict

app = FastAPI(
    title="Health Insurance Prediction API",
    version="1.0"
)


class InsuranceRequest(BaseModel):
    Age: int
    Number_of_Dependants: int
    Income_in_Lakhs: int
    Genetical_Risk: int
    Insurance_Plan: str
    Employment_Status: str
    Gender: str
    Marital_Status: str
    BMI_Category: str
    Smoking_Status: str
    Region: str
    Medical_History: str
    Physical_Activity: str = "Medium"
    Stress_Level: str = "Medium"


@app.get("/")
def home():
    return {"status": "API Running"}


@app.post("/predict")
def predict_cost(request: InsuranceRequest):
    input_dict = {
        "Age": request.Age,
        "Number of Dependants": request.Number_of_Dependants,
        "Income in Lakhs": request.Income_in_Lakhs,
        "Genetical Risk": request.Genetical_Risk,
        "Insurance Plan": request.Insurance_Plan,
        "Employment Status": request.Employment_Status,
        "Gender": request.Gender,
        "Marital Status": request.Marital_Status,
        "BMI Category": request.BMI_Category,
        "Smoking Status": request.Smoking_Status,
        "Region": request.Region,
        "Medical History": request.Medical_History,
        "Physical Activity": request.Physical_Activity,
        "Stress Level": request.Stress_Level,
    }

    prediction = predict(input_dict)

    return {
        "Predicted Health Insurance Cost": prediction
    }