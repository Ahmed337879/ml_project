"""
pipeline_prefect.py
Orchestration du pipeline ML avec Prefect (tasks + flows).

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train      (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow api        (atelier 4)
    python pipeline_prefect.py --flow cd         (atelier 6 : Docker)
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
# API accessible depuis Windows (WSL) : écoute sur toutes les interfaces
API_HOST = "0.0.0.0"  # nosec B104
REPO_URL = "https://github.com/Ahmed337879/ml_project.git"

# Atelier 6 : Docker (le compte Docker Hub se règle avec : export DOCKER_HUB_USER=...)
IMAGE_NAME = os.getenv("IMAGE_NAME", "ahmed_atrous_4dasi16_mlops")
DOCKER_HUB_USER = os.getenv("DOCKER_HUB_USER", "ton_user_dockerhub")
CONTAINER_NAME = "churn-api"

# Seuls nos fichiers sont analysés (sinon venv/ est scanné : très lent)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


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


# ----------------------------------------------------------------- task : API
@task(name="Lancer l'API FastAPI")
def run_api():
    """Atelier 4 : démarre l'API FastAPI (app.py) avec uvicorn sur le port 8000.

    La tâche reste active tant que l'API tourne (Ctrl + C pour arrêter).
    """
    logger = get_run_logger()
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Aucun modèle : lance d'abord --flow train")
    logger.info("API sur http://127.0.0.1:8000/docs (Ctrl + C pour arrêter)")
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        API_HOST,
        "--port",
        "8000",
    ]
    return subprocess.run(command, check=False).returncode  # nosec B603


# -------------------------------------------------------------- tasks : Docker
@task(name="Construire l'image Docker")
def docker_build():
    """Atelier 6 : construit l'image à partir du Dockerfile."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Aucun modèle : lance d'abord --flow train")
    return run_command(["docker", "build", "-t", IMAGE_NAME, "."])


@task(name="Pousser l'image sur Docker Hub")
def docker_push():
    """Tague l'image avec le compte Docker Hub puis la pousse."""
    remote = f"{DOCKER_HUB_USER}/{IMAGE_NAME}:latest"
    run_command(["docker", "tag", IMAGE_NAME, remote])
    return run_command(["docker", "push", remote])


@task(name="Lancer le conteneur")
def docker_run():
    """Supprime l'ancien conteneur puis lance le nouveau sur le port 8000."""
    logger = get_run_logger()
    run_command(["docker", "rm", "-f", CONTAINER_NAME])
    run_command(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            "8000:8000",
            IMAGE_NAME,
        ]
    )
    logger.info("API dans Docker : http://127.0.0.1:8000/docs")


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


@flow(name="api")
def api_flow():
    """Atelier 4 : lance l'API de prédiction."""
    run_api()


@flow(name="cd")
def cd_flow(push: bool = True):
    """Atelier 6 - Déploiement continu : build, push sur Docker Hub, run."""
    docker_build()
    if push:
        docker_push()
    docker_run()


FLOWS = {
    "cd": cd_flow,
    "api": api_flow,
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
