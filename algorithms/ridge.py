import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from algorithms.base import BaseRegressor


class RidgeRegression(BaseRegressor):
    """Ridge (L2-regularized) linear regression."""

    name = "Ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> np.ndarray:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=self.alpha, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline.predict(X_test)
