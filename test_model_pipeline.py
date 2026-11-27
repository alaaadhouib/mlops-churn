"""
test_model_pipeline.py
Unit tests for the functions in model_pipeline.py (run with: pytest).
"""

from main import SAMPLE_CUSTOMER
from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def test_prepare_data():
    """The data is split 80/20, cleaned and fully numeric."""
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) == 8000 and len(X_test) == 2000
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert "Exited" not in X_train.columns
    assert X_train.isna().sum().sum() == 0
    assert set(X_train["Gender"].unique()) <= {0, 1}


def test_train_and_evaluate():
    """A trained model gives metrics between 0 and 1, better than chance."""
    X_train, X_test, y_train, y_test = prepare_data()
    model = train_model(X_train, y_train, n_estimators=10)
    results = evaluate_model(model, X_test, y_test)
    for metric in ("accuracy", "precision", "recall", "f1"):
        assert 0 <= results[metric] <= 1
    assert results["accuracy"] > 0.75


def test_save_and_load(tmp_path):
    """A saved model, once loaded, makes the same predictions."""
    X_train, X_test, y_train, _ = prepare_data()
    model = train_model(X_train, y_train, n_estimators=10)
    model_file = tmp_path / "model.joblib"
    save_model(model, str(model_file))
    loaded = load_model(str(model_file))
    assert (loaded.predict(X_test) == model.predict(X_test)).all()


def test_predict():
    """A prediction for one raw customer is 0 (stays) or 1 (leaves)."""
    X_train, _, y_train, _ = prepare_data()
    model = train_model(X_train, y_train, n_estimators=10)
    assert predict(model, SAMPLE_CUSTOMER) in (0, 1)
