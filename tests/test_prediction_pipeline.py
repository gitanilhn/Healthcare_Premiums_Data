import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.prediction import preprocess_input


def test_preprocess_input_matches_training_columns():
    sample_input = {
        "Age": 35,
        "Number of Dependants": 2,
        "Income in Lakhs": 20,
        "Genetic Risk": 3,
        "Insurance Plan": "Silver",
        "Employment Status": "Salaried",
        "Gender": "Male",
        "Marital Status": "Unmarried",
        "BMI Category": "Obesity",
        "Smoking Status": "Occasional",
        "Region": "Northwest",
        "Medical History": "diabetes & none",
    }

    # The API uses a different key casing than the training code, so this test ensures
    # the preprocessing layer maps the request shape to the trained feature set.
    sample_input = {
        "Age": 35,
        "Number of Dependants": 2,
        "Income in Lakhs": 20,
        "Genetic Risk": 3,
        "Insurance Plan": "Silver",
        "Employment Status": "Salaried",
        "Gender": "Male",
        "Marital Status": "Unmarried",
        "BMI Category": "Obesity",
        "Smoking Status": "Occasional",
        "Region": "Northwest",
        "Medical History": "diabetes & none",
    }

    df = preprocess_input(sample_input)
    assert list(df.columns) == [
        'age',
        'number_of_dependants',
        'income_lakhs',
        'insurance_plan',
        'normalized_risk_score',
        'lifestyle_risk_score',
        'gender_Male',
        'region_Northwest',
        'region_Southeast',
        'region_Southwest',
        'marital_status_Unmarried',
        'bmi_category_Obesity',
        'bmi_category_Overweight',
        'bmi_category_Underweight',
        'smoking_status_Occasional',
        'smoking_status_Regular',
        'employment_status_Salaried',
        'employment_status_Self-Employed',
    ]
