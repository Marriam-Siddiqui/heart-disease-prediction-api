import requests
import json

# Customer data
customer = {
    "gender": 1,
    "SeniorCitizen": 0,
    "Partner": 0,
    "Dependents": 0,
    "tenure": 2,
    "PhoneService": 1,
    "MultipleLines_Yes": 0,
    "MultipleLines_No_phone_service": 0,
    "InternetService_Fiber_optic": 0,
    "InternetService_No": 0,
    "OnlineSecurity_Yes": 0,
    "OnlineSecurity_No_internet_service": 0,
    "OnlineBackup_Yes": 0,
    "OnlineBackup_No_internet_service": 0,
    "DeviceProtection_Yes": 0,
    "DeviceProtection_No_internet_service": 0,
    "TechSupport_Yes": 0,
    "TechSupport_No_internet_service": 0,
    "StreamingTV_Yes": 0,
    "StreamingTV_No_internet_service": 0,
    "StreamingMovies_Yes": 0,
    "StreamingMovies_No_internet_service": 0,
    "Contract_One_year": 0,
    "Contract_Two_year": 0,
    "PaperlessBilling": 1,
    "PaymentMethod_Credit_card": 0,
    "PaymentMethod_Electronic_check": 1,
    "PaymentMethod_Mailed_check": 0,
    "MonthlyCharges": 70.70,
    "TotalCharges": 151.65
}

# Send to API (heart disease project uses the feature-based /predict on port 8000)
import pytest
import requests


@pytest.mark.skipif(True, reason="Requires running API; enable when server is available")
def test_predict_endpoint():
    try:
        response = requests.post('http://127.0.0.1:8000/predict', json={
            "age": 60, "sex": 1, "cp": 3, "trestbps": 140, "chol": 239,
            "fbs": 0, "restecg": 1, "thalach": 160, "exang": 0,
            "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 2
        }, timeout=5)
    except requests.exceptions.RequestException:
        pytest.skip('API not reachable')

    assert response.status_code == 200