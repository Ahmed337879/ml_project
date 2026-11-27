"""Tests unitaires des fonctions de model_pipeline.py."""

import pandas as pd
import pytest

from model_pipeline import (
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def csv_file(tmp_path):
    """Crée un petit CSV au format Churn_Modelling pour les tests."""
    n = 60
    df = pd.DataFrame(
        {
            "RowNumber": range(n),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Ali"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France", "Spain", "Germany"] * (n // 3),
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [20 + i % 50 for i in range(n)],
            "Balance": [1000.0 * i for i in range(n)],
            "Exited": [0, 1] * (n // 2),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def test_prepare_data_split(csv_file):
    """prepare_data sépare 80/20 et supprime les identifiants."""
    X_train, X_test, y_train, y_test, _ = prepare_data(csv_file)
    assert len(X_train) == 48
    assert len(X_test) == 12
    assert "CustomerId" not in X_train.columns
    assert "Exited" not in X_train.columns


def test_prepare_data_bad_target(csv_file):
    """Une colonne cible absente lève une ValueError."""
    with pytest.raises(ValueError):
        prepare_data(csv_file, target="inexistante")


def test_train_save_load_predict(csv_file, tmp_path):
    """Le modèle sauvegardé puis rechargé prédit autant de lignes que X_test."""
    X_train, X_test, y_train, _, preprocessor = prepare_data(csv_file)
    model = train_model(X_train, y_train, preprocessor, n_estimators=10)
    path = tmp_path / "model.joblib"
    save_model(model, path)
    loaded = load_model(path)
    assert len(predict(loaded, X_test)) == len(X_test)
