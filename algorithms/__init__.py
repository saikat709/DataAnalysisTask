from algorithms.base import BaseRegressor
from algorithms.lasso import LassoRegression
from algorithms.ols import OLSRegression
from algorithms.ridge import RidgeRegression

# Register algorithms here in display order.
# To add a new algorithm, create a new file in `algorithms/` implementing
# `BaseRegressor`, import it above, and append an instance to `ALGORITHMS`.
ALGORITHMS: list[BaseRegressor] = [
    OLSRegression(),
    LassoRegression(),
    RidgeRegression(),
]

__all__ = [
    "ALGORITHMS",
    "BaseRegressor",
    "OLSRegression",
    "LassoRegression",
    "RidgeRegression",
]
