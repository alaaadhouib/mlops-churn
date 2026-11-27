"""
main.py
Command-line entry point for the customer churn pipeline.

Examples:
    python main.py --prepare     # load and prepare the data only
    python main.py --train       # prepare + train + save the model
    python main.py --evaluate    # prepare + load the saved model + evaluate
    python main.py --predict     # load the saved model + predict a sample customer
    python main.py --all         # every step
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Example customer (row 5 of the CSV, also used in the original notebook)
SAMPLE_CUSTOMER = {
    "CreditScore": 850,
    "Gender": "Female",
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


def main():
    parser = argparse.ArgumentParser(description="Customer churn ML pipeline")
    parser.add_argument(
        "--prepare", action="store_true", help="load and prepare the data"
    )
    parser.add_argument(
        "--train", action="store_true", help="train the model and save it"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="evaluate the saved model"
    )
    parser.add_argument(
        "--predict", action="store_true", help="predict a sample customer"
    )
    parser.add_argument("--all", action="store_true", help="run every step")
    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="path to the CSV file"
    )
    parser.add_argument(
        "--model", default="classifier.joblib", help="path to the model file"
    )
    args = parser.parse_args()

    needs_data = args.prepare or args.train or args.evaluate or args.all
    if not (needs_data or args.predict):
        parser.print_help()
        return

    if needs_data:
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        print(f"Data ready: {len(X_train)} train rows, {len(X_test)} test rows")

    if args.train or args.all:
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)

    if args.predict or args.all:
        model = load_model(args.model)
        label = predict(model, SAMPLE_CUSTOMER)
        answer = "leaves (1)" if label == 1 else "stays (0)"
        print(f"Prediction for the sample customer: {answer}")


if __name__ == "__main__":
    main()
