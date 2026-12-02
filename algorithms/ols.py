import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from algorithms.base import BaseRegressor


class OLSRegression(BaseRegressor):
    """Ordinary Least Squares (OLS) linear regression."""

    name = "OLS"

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> np.ndarray:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline.predict(X_test)
