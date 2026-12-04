"""
app.py
Expose la fonction predict() du modèle de churn comme service REST (FastAPI).

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive (Swagger) :
    http://127.0.0.1:8000/docs
"""

import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

MODEL_PATH = "model.joblib"
DATA_PATH = "Churn_Modelling.csv"

app = FastAPI(
    title="API Churn Prediction",
    description="Prédit si un client de la banque va partir (1) ou rester (0).",
    version="1.0",
)

model = None


class Customer(BaseModel):
    """Caractéristiques d'un client (mêmes colonnes que le CSV, sans la cible)."""

    CreditScore: int = Field(..., ge=300, le=900, examples=[619])
    Geography: str = Field(..., examples=["France"])
    Gender: str = Field(..., examples=["Female"])
    Age: int = Field(..., ge=18, le=100, examples=[42])
    Tenure: int = Field(..., ge=0, le=10, examples=[2])
    Balance: float = Field(..., ge=0, examples=[0.0])
    NumOfProducts: int = Field(..., ge=1, le=4, examples=[1])
    HasCrCard: int = Field(..., ge=0, le=1, examples=[1])
    IsActiveMember: int = Field(..., ge=0, le=1, examples=[1])
    EstimatedSalary: float = Field(..., ge=0, examples=[101348.88])


class RetrainParams(BaseModel):
    """Hyperparamètres pour réentraîner le modèle (perspective de l'atelier)."""

    n_estimators: int = Field(100, ge=10, le=1000, examples=[200])


def get_model():
    """Charge le modèle depuis le disque (une seule fois)."""
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=f"Modèle introuvable ({MODEL_PATH}). "
                "Lance d'abord : python main.py --train",
            )
        model = load_model(MODEL_PATH)
    return model


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Churn en ligne. Documentation : /docs"}


@app.post("/predict")
def predict_route(customer: Customer):
    """Effectue une prédiction pour un client.

    Args:
        customer: les caractéristiques du client (JSON).
    Returns:
        dict: la prédiction (0 = reste, 1 = part) et sa probabilité.
    Raises:
        HTTPException: si le modèle est absent ou si la prédiction échoue.
    """
    current_model = get_model()
    try:
        data = pd.DataFrame([customer.model_dump()])
        prediction = int(predict(current_model, data)[0])
        probability = float(current_model.predict_proba(data)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur : {exc}") from exc
    return {
        "prediction": prediction,
        "label": "Le client va partir" if prediction == 1 else "Le client reste",
        "probability_churn": round(probability, 4),
    }


@app.post("/retrain")
def retrain_route(params: RetrainParams):
    """Réentraîne le modèle avec de nouveaux hyperparamètres (bonus)."""
    global model
    try:
        X_train, _, y_train, _, preprocessor = prepare_data(DATA_PATH)
        model = train_model(
            X_train, y_train, preprocessor, n_estimators=params.n_estimators
        )
        save_model(model, MODEL_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur : {exc}") from exc
    return {"message": "Modèle réentraîné", "n_estimators": params.n_estimators}
