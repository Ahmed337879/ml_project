"""
model_pipeline.py
Fonctions modularisées du pipeline Machine Learning :
prepare_data -> train_model -> evaluate_model -> save_model / load_model
"""

# a. Imports nécessaires
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Colonnes sans valeur prédictive (identifiants) à supprimer
DEFAULT_DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]


# b. Implémentation des fonctions
def prepare_data(
    path, target="Exited", drop_columns=None, test_size=0.2, random_state=42
):
    """Charger et prétraiter les données.

    Args:
        path (str): chemin du fichier CSV.
        target (str): nom de la colonne à prédire.
        drop_columns (list): colonnes à supprimer (identifiants...).
        test_size (float): proportion du jeu de test.
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (X_train, X_test, y_train, y_test, preprocessor)
    """
    df = pd.read_csv(path)
    print(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    if target not in df.columns:
        raise ValueError(f"La colonne cible '{target}' est absente du fichier.")

    # Nettoyage : doublons, colonnes inutiles, valeurs manquantes
    df = df.drop_duplicates()
    drop_columns = DEFAULT_DROP_COLUMNS if drop_columns is None else drop_columns
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])
    df = df.dropna(subset=[target])

    X = df.drop(columns=[target])
    y = df[target]

    # Encodage des variables catégorielles + normalisation des numériques
    cat_cols = X.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train : {len(X_train)} lignes | Test : {len(X_test)} lignes")
    return X_train, X_test, y_train, y_test, preprocessor


def train_model(X_train, y_train, preprocessor, n_estimators=100, random_state=42):
    """Entraîner le modèle (prétraitement + RandomForest dans un même Pipeline).

    Returns:
        sklearn.pipeline.Pipeline: le modèle entraîné.
    """
    model = Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators, random_state=random_state
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    print("Modèle entraîné.")
    return model


def evaluate_model(model, X_test, y_test):
    """Évaluer les performances du modèle sur le jeu de test.

    Returns:
        dict: accuracy, precision, recall, f1.
    """
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    for name, value in metrics.items():
        print(f"{name:<10}: {value:.4f}")
    print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :\n", classification_report(y_test, y_pred))
    return metrics


def save_model(model, path="model.joblib"):
    """Sauvegarder le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charger un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return model


def predict(model, data):
    """Prédire la classe de nouvelles données avec le modèle entraîné.

    Args:
        model: modèle entraîné (Pipeline scikit-learn).
        data (pd.DataFrame): lignes à prédire, mêmes colonnes que X.

    Returns:
        numpy.ndarray: classes prédites.
    """
    return model.predict(data)
