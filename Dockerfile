# Image de l'API de prédiction de churn (FastAPI + modèle scikit-learn)
FROM python:3.14-slim

# Pas de fichiers .pyc, logs affichés directement, pas de cache pip
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 1) Dépendances d'abord (couche mise en cache tant que la liste ne change pas)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Seulement les fichiers nécessaires à l'API (modèle + données pour /retrain)
COPY app.py model_pipeline.py model.joblib Churn_Modelling.csv ./

# 3) Utilisateur non-root (bonne pratique de sécurité)
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# 4) Lancement du web service FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
