"""Tests de l'API FastAPI (app.py)."""

import os

import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

CUSTOMER = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


def test_home():
    """La route / répond."""
    assert client.get("/").status_code == 200


def test_predict_invalid_data():
    """Un client incomplet est refusé (422)."""
    assert client.post("/predict", json={"Age": 42}).status_code == 422


@pytest.mark.skipif(not os.path.exists("model.joblib"), reason="modèle absent")
def test_predict_ok():
    """Un client valide reçoit une prédiction 0 ou 1."""
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)
