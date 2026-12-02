from abc import ABC, abstractmethod
import numpy as np


class BaseRegressor(ABC):
    """Base interface for all regression algorithms."""

    name: str = "Base"

    @abstractmethod
    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> np.ndarray:
        """Fit the model on training data and return predictions for X_test."""
        raise NotImplementedError
