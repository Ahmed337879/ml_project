"""
pipeline_prefect.py
Orchestration du pipeline ML avec Prefect (tasks + flows).

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train      (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
"""

import argparse
import os

# subprocess : commandes fixes, sans entrée utilisateur
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
TARGET = "Exited"
MODEL_PATH = "model.joblib"
REPO_URL = "https://github.com/Ahmed337879/ml_project.git"

# Seuls nos fichiers sont analysés (sinon venv/ est scanné : très lent)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Exécute une commande shell, affiche sa sortie, échoue si code != 0."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    # liste d'arguments, sans shell=True
    result = subprocess.run(  # nosec B603
        command, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec de : {' '.join(command)}")
    return result.returncode


# ---------------------------------------------------------------- tasks : code
@task(name="Récupérer le projet (git)")
def fetch_project():
    """Étape 06 : récupère la dernière version du projet depuis GitHub.

    Non bloquant : si git échoue (pas de réseau, modifications locales),
    le pipeline continue avec la version locale.
    """
    logger = get_run_logger()
    if not os.path.isdir(".git"):
        logger.warning("Pas de dépôt git ici : git clone %s", REPO_URL)
        return None
    try:
        return run_command(["git", "pull", "--ff-only"])
    except RuntimeError:
        logger.warning("git pull impossible : on garde la version locale.")
        return None


@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les bibliothèques listées dans requirements.txt."""
    return run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )


@task(name="Formatage du code")
def format_code():
    """Formate le code avec black."""
    return run_command([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code")
def check_quality():
    """Vérifie le style et les erreurs avec flake8."""
    return run_command(
        [sys.executable, "-m", "flake8", "--max-line-length=88", *PROJECT_FILES]
    )


@task(name="Sécurité du code")
def check_security():
    """Cherche les failles de sécurité avec bandit (sévérité moyenne et haute)."""
    return run_command([sys.executable, "-m", "bandit", "-ll", *PROJECT_FILES])


@task(name="Tests unitaires")
def run_tests():
    """Exécute les tests unitaires du dossier tests/ avec pytest."""
    return run_command([sys.executable, "-m", "pytest", "tests", "-v"])


# ------------------------------------------------------------ tasks : données
@task(name="Préparation des données", cache_policy=NO_CACHE)
def prepare_task():
    """Charge et prétraite les données."""
    return prepare_data(DATA_PATH, TARGET)


@task(name="Entraînement du modèle", cache_policy=NO_CACHE)
def train_task(data):
    """Entraîne le modèle."""
    X_train, _, y_train, _, preprocessor = data
    return train_model(X_train, y_train, preprocessor)


@task(name="Sauvegarde du modèle", cache_policy=NO_CACHE)
def save_task(model):
    """Sauvegarde le modèle avec joblib."""
    save_model(model, MODEL_PATH)


@task(name="Chargement du modèle", cache_policy=NO_CACHE)
def load_task():
    """Charge le modèle sauvegardé."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Aucun modèle : lance d'abord --flow train")
    return load_model(MODEL_PATH)


@task(name="Évaluation du modèle", cache_policy=NO_CACHE)
def evaluate_task(model, data):
    """Évalue le modèle sur le jeu de test."""
    _, X_test, _, y_test, _ = data
    return evaluate_model(model, X_test, y_test)


@task(name="Prédiction", cache_policy=NO_CACHE)
def predict_task(model, data, n=5):
    """Prédit les n premiers clients du jeu de test."""
    logger = get_run_logger()
    _, X_test, _, y_test, _ = data
    preds = predict(model, X_test.head(n))
    for real, pred in zip(y_test.head(n), preds):
        logger.info("Réel : %s | Prédit : %s", real, pred)
    return preds


# ---------------------------------------------------------------------- flows
@flow(name="code")
def code_flow():
    """Dépendances + formatage + qualité + sécurité + tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    """Préparation des données + entraînement + sauvegarde."""
    data = prepare_task()
    model = train_task(data)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle + évaluation."""
    data = prepare_task()
    model = load_task()
    return evaluate_task(model, data)


@flow(name="predict")
def predict_flow():
    """Chargement du modèle + prédiction sur quelques clients."""
    data = prepare_task()
    model = load_task()
    return predict_task(model, data)


@flow(name="all")
def all_flow():
    """Pipeline complet : git, code, puis données (étapes 2-3-4-6), prédiction."""
    fetch_project()
    code_flow()
    data = prepare_task()
    model = train_task(data)
    save_task(model)
    metrics = evaluate_task(model, data)
    predict_task(model, data)
    return metrics


@flow(name="fetch")
def fetch_flow():
    """Étape 06 : récupère le projet depuis GitHub."""
    fetch_project()


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "fetch": fetch_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré par Prefect")
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()
