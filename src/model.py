"""
Baseline Matching Model for Business Entity Resolution.

This module provides a modular, lightweight classification baseline using scikit-learn's
LogisticRegression. It supports training on pair features, predicting positive match
probabilities, and binary decision-making with configurable decision thresholds.
"""

import logging
from typing import Any, Dict, Optional, Union
import numpy as np
from sklearn.linear_model import LogisticRegression

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def train_model(
    X_train: Any,
    y_train: Any,
    class_weight: Optional[Union[str, Dict[Any, float]]] = "balanced",
    random_state: int = 42,
    max_iter: int = 1000,
    **kwargs: Any,
) -> LogisticRegression:
    """
    Train a baseline Logistic Regression classifier for entity pair matching.

    Args:
        X_train: Feature matrix of shape (n_samples, n_features).
        y_train: Target vector of shape (n_samples,).
        class_weight: Weights associated with classes. Default is 'balanced'.
        random_state: Random seed for solver reproducibility. Default is 42.
        max_iter: Maximum number of iterations for the solver to converge. Default is 1000.
        **kwargs: Additional keyword arguments passed to LogisticRegression.

    Returns:
        Fitted LogisticRegression model instance.

    Raises:
        ValueError: If X_train or y_train are empty or have mismatched sample lengths.
    """
    if X_train is None or len(X_train) == 0:
        raise ValueError("X_train cannot be empty or None.")
    if y_train is None or len(y_train) == 0:
        raise ValueError("y_train cannot be empty or None.")
    if len(X_train) != len(y_train):
        raise ValueError(
            f"Mismatched lengths: X_train has {len(X_train)} samples, y_train has {len(y_train)}."
        )

    logger.info(
        f"Training baseline LogisticRegression model on {len(X_train)} samples "
        f"with class_weight='{class_weight}'..."
    )

    model = LogisticRegression(
        class_weight=class_weight,
        random_state=random_state,
        max_iter=max_iter,
        **kwargs,
    )
    model.fit(X_train, y_train)

    logger.info("Model training completed successfully.")
    return model


def predict_probabilities(model: LogisticRegression, X: Any) -> np.ndarray:
    """
    Predict positive/match class probabilities for candidate entity pairs.

    Args:
        model: Fitted classification model (e.g. LogisticRegression).
        X: Feature matrix of shape (n_samples, n_features).

    Returns:
        1D numpy array of probabilities for the positive/match class (class 1).

    Raises:
        ValueError: If X is empty or model is invalid.
    """
    if X is None or len(X) == 0:
        raise ValueError("X cannot be empty or None.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("Provided model does not support predict_proba.")

    probabilities = model.predict_proba(X)

    # Determine index of positive match class (class 1)
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            pos_idx = classes.index(1)
        elif True in classes:
            pos_idx = classes.index(True)
        else:
            pos_idx = 1 if probabilities.shape[1] > 1 else 0
    else:
        pos_idx = 1 if probabilities.shape[1] > 1 else 0

    return probabilities[:, pos_idx]


def predict_matches(
    model: LogisticRegression, X: Any, threshold: float = 0.5
) -> np.ndarray:
    """
    Predict binary match decisions (0 or 1) based on a configurable probability threshold.

    Args:
        model: Fitted classification model.
        X: Feature matrix of shape (n_samples, n_features).
        threshold: Probability threshold above which a pair is predicted as a match (class 1).
                   Must be between 0.0 and 1.0.

    Returns:
        1D numpy array of binary integers (0 or 1).

    Raises:
        ValueError: If threshold is outside [0.0, 1.0] or X is empty.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}")

    probabilities = predict_probabilities(model, X)
    predictions = (probabilities >= threshold).astype(int)
    return predictions


def run_self_tests() -> None:
    """Run synthetic self-test to verify model training, probabilities, and thresholds."""
    print("Running synthetic self-tests for src/model.py...")

    # Generate synthetic binary classification dataset with class imbalance
    np.random.seed(42)
    n_samples = 100
    n_features = 4

    # Class 0: centered at -1, Class 1: centered at +1 (20% positive class)
    y_synth = np.array([0] * 80 + [1] * 20)
    X_synth = np.random.randn(n_samples, n_features)
    X_synth[y_synth == 1] += 1.5

    # 1. Test Model Training
    model = train_model(X_synth, y_synth, random_state=42)
    assert hasattr(model, "classes_"), "Model training failed to attach classes_ attribute."
    print("  [PASS] train_model successfully fitted model.")

    # 2. Test Probability Prediction
    probs = predict_probabilities(model, X_synth)
    assert isinstance(probs, np.ndarray), "predict_probabilities should return a numpy array."
    assert probs.shape == (n_samples,), f"Expected shape ({n_samples},), got {probs.shape}"
    assert np.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities must be in range [0.0, 1.0]."
    print(
        f"  [PASS] predict_probabilities returned valid probabilities "
        f"(min={probs.min():.3f}, max={probs.max():.3f})."
    )

    # 3. Test Threshold Predictions
    preds_default = predict_matches(model, X_synth, threshold=0.5)
    preds_low = predict_matches(model, X_synth, threshold=0.3)
    preds_high = predict_matches(model, X_synth, threshold=0.8)

    assert set(np.unique(preds_default)).issubset({0, 1}), "Predictions must be binary 0 or 1."
    assert (
        np.sum(preds_low) >= np.sum(preds_default)
    ), "Lower threshold should predict >= matches than default threshold."
    assert (
        np.sum(preds_default) >= np.sum(preds_high)
    ), "Default threshold should predict >= matches than higher threshold."

    print(
        f"  [PASS] predict_matches threshold scaling test passed:\n"
        f"         - thresh=0.3 -> {np.sum(preds_low)} positive matches\n"
        f"         - thresh=0.5 -> {np.sum(preds_default)} positive matches\n"
        f"         - thresh=0.8 -> {np.sum(preds_high)} positive matches"
    )

    print("All synthetic self-tests passed successfully!")


if __name__ == "__main__":
    run_self_tests()
