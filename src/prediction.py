import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = BASE_DIR / "artifacts"
artifact_payload = joblib.load(ARTIFACT_DIR / "model.pkl")

if isinstance(artifact_payload, dict):
    model = artifact_payload.get("model")
    scaler = artifact_payload.get("scaler")
    feature_columns = artifact_payload.get("feature_columns", [])
else:
    model = artifact_payload
    scaler = None
    feature_columns = []


def calculate_normalized_risk(medical_history):
    risk_scores = {
        "diabetes": 6,
        "heart disease": 8,
        "high blood pressure": 6,
        "thyroid": 5,
        "no disease": 0,
        "none": 0,
    }

    diseases = [d.strip().lower() for d in str(medical_history).split("&") if d.strip()]
    total_risk_score = sum(risk_scores.get(disease, 0) for disease in diseases)
    return total_risk_score / 14 if total_risk_score else 0.0


def calculate_income_level(income_lakhs):
    if income_lakhs < 10:
        return "<10L"
    if income_lakhs < 25:
        return "10L - 25L"
    if income_lakhs < 40:
        return "25L - 40L"
    return "> 40L"


def calculate_lifestyle_risk_score(physical_activity, stress_level):
    physical = {"High": 0, "Medium": 1, "Low": 4}
    stress = {"High": 4, "Medium": 1, "Low": 0}
    return physical.get(str(physical_activity).strip().title(), 1) + stress.get(str(stress_level).strip().title(), 1)


def get_input_value(input_dict, *keys, default=None):
    for key in keys:
        if key in input_dict and input_dict[key] is not None:
            return input_dict[key]
    return default


def preprocess_input(input_dict):
    expected_columns = feature_columns or [
        "age",
        "number_of_dependants",
        "income_lakhs",
        "insurance_plan",
        "normalized_risk_score",
        "lifestyle_risk_score",
        "gender_Male",
        "region_Northwest",
        "region_Southeast",
        "region_Southwest",
        "marital_status_Unmarried",
        "bmi_category_Obesity",
        "bmi_category_Overweight",
        "bmi_category_Underweight",
        "smoking_status_Occasional",
        "smoking_status_Regular",
        "employment_status_Salaried",
        "employment_status_Self-Employed",
    ]

    insurance_plan_encoding = {"Bronze": 1, "Silver": 2, "Gold": 3}
    df = pd.DataFrame(0, columns=expected_columns, index=[0])

    age = get_input_value(input_dict, "Age", default=0)
    number_of_dependants = get_input_value(input_dict, "Number of Dependants", "Number_of_Dependants", default=0)
    income_lakhs = get_input_value(input_dict, "Income in Lakhs", "Income_in_Lakhs", default=0)
    insurance_plan = get_input_value(input_dict, "Insurance Plan", "Insurance_Plan", default="Bronze")
    gender = get_input_value(input_dict, "Gender", default="")
    region = get_input_value(input_dict, "Region", default="")
    marital_status = get_input_value(input_dict, "Marital Status", "Marital_Status", default="")
    bmi_category = get_input_value(input_dict, "BMI Category", "BMI_Category", default="")
    smoking_status = get_input_value(input_dict, "Smoking Status", "Smoking_Status", default="")
    employment_status = get_input_value(input_dict, "Employment Status", "Employment_Status", default="")
    medical_history = get_input_value(input_dict, "Medical History", "Medical_History", default="")
    physical_activity = get_input_value(input_dict, "Physical Activity", "Physical_Activity", default="Medium")
    stress_level = get_input_value(input_dict, "Stress Level", "Stress_Level", default="Medium")

    df["age"] = age
    df["number_of_dependants"] = number_of_dependants
    df["income_lakhs"] = income_lakhs
    df["insurance_plan"] = insurance_plan_encoding.get(str(insurance_plan).strip().title(), 1)
    df["normalized_risk_score"] = calculate_normalized_risk(medical_history)
    df["lifestyle_risk_score"] = calculate_lifestyle_risk_score(physical_activity, stress_level)

    if gender.lower() == "male":
        df["gender_Male"] = 1

    if region.lower() == "northwest":
        df["region_Northwest"] = 1
    elif region.lower() == "southeast":
        df["region_Southeast"] = 1
    elif region.lower() == "southwest":
        df["region_Southwest"] = 1

    if marital_status.lower() == "unmarried":
        df["marital_status_Unmarried"] = 1

    if bmi_category.lower() == "obesity":
        df["bmi_category_Obesity"] = 1
    elif bmi_category.lower() == "overweight":
        df["bmi_category_Overweight"] = 1
    elif bmi_category.lower() == "underweight":
        df["bmi_category_Underweight"] = 1

    if smoking_status.lower() == "occasional":
        df["smoking_status_Occasional"] = 1
    elif smoking_status.lower() == "regular":
        df["smoking_status_Regular"] = 1

    if employment_status.lower() == "salaried":
        df["employment_status_Salaried"] = 1
    elif employment_status.lower() == "self-employed":
        df["employment_status_Self-Employed"] = 1

    df["income_level"] = calculate_income_level(income_lakhs)
    df["income_level"] = df["income_level"].map({"<10L": 1, "10L - 25L": 2, "25L - 40L": 3, "> 40L": 4})

    scaling_columns = ["age", "number_of_dependants", "income_level", "income_lakhs", "insurance_plan", "lifestyle_risk_score"]
    scaled_values = pd.DataFrame(
        scaler.transform(df[scaling_columns]),
        columns=scaling_columns,
        index=df.index,
    )
    df[scaling_columns] = scaled_values
    df.drop(columns=["income_level"], inplace=True)

    return df[expected_columns]


def predict(input_dict):
    processed_df = preprocess_input(input_dict)
    prediction = model.predict(processed_df)
    return int(prediction[0])