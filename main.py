"""
main.py
Exécution des étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --all
"""

import argparse
import os

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline Machine Learning")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Fichier CSV")
    parser.add_argument("--target", default="Exited", help="Colonne cible")
    parser.add_argument("--model", default="model.joblib", help="Fichier du modèle")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et sauvegarder")
    parser.add_argument("--evaluate", action="store_true", help="Charger et évaluer")
    parser.add_argument("--all", action="store_true", help="Toutes les étapes")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.all):
        parser.print_help()
        return

    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        args.data, args.target
    )

    if args.train or args.all:
        model = train_model(X_train, y_train, preprocessor)
        save_model(model, args.model)

    if args.evaluate or args.all:
        if not os.path.exists(args.model):
            print(f"Aucun modèle trouvé ({args.model}).")
            print("Lance d'abord : python main.py --train")
            return
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
