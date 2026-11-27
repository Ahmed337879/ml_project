"""
deploiement_prefect.py
Étape 05 : déploie les flows et planifie le pipeline complet une fois par jour.

Prérequis (terminal 1) : prefect server start
Lancement (terminal 2) :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py
Déclenchement manuel (terminal 3) :
    prefect deployment ls
    prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    predict_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        # Pipeline complet planifié tous les jours à 02:00 (heure de Tunis)
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),
            tags=["mlops", "full-pipeline"],
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops", "code"]),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict", tags=["mlops", "prediction"]
        ),
    )
