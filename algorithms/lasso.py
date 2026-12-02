import numpy as np
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from algorithms.base import BaseRegressor


class LassoRegression(BaseRegressor):
    """Lasso (L1-regularized) linear regression."""

    name = "Lasso"

    def __init__(self, alpha: float = 0.1, max_iter: int = 10000) -> None:
        self.alpha = alpha
        self.max_iter = max_iter

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> np.ndarray:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Lasso(alpha=self.alpha, max_iter=self.max_iter, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline.predict(X_test)
