"""Train and evaluate regression models for insurance cost prediction."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from infra.settings import settings

logger = logging.getLogger(__name__)

FEATURES = ["age", "sex_encoded", "bmi", "children", "smoker_encoded", "region"]
TARGET = "charges"


@dataclass
class ModelResult:
    """Holds a trained model and its evaluation metrics."""

    name: str
    model: LinearRegression | RandomForestRegressor | GradientBoostingRegressor
    r2: float
    mae: float
    rmse: float
    feature_names: list[str]


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One-hot encode region and scale numeric features.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Feature matrix X and target vector y.
    """
    df_model = df[FEATURES + [TARGET]].copy()
    df_model = pd.get_dummies(df_model, columns=["region"], drop_first=True)
    X = df_model.drop(columns=[TARGET])
    y = df_model[TARGET]
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train/test split with configured seed and size.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        X_train, X_test, y_train, y_test.
    """
    return train_test_split(
        X, y, test_size=settings.test_size, random_state=settings.random_seed
    )


def _evaluate(
    name: str,
    model: LinearRegression | RandomForestRegressor | GradientBoostingRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
) -> ModelResult:
    y_pred = model.predict(X_test)
    result = ModelResult(
        name=name,
        model=model,
        r2=r2_score(y_test, y_pred),
        mae=mean_absolute_error(y_test, y_pred),
        rmse=np.sqrt(mean_squared_error(y_test, y_pred)),
        feature_names=feature_names,
    )
    logger.info("%s — R2: %.4f | MAE: $%.0f | RMSE: $%.0f", name, result.r2, result.mae, result.rmse)
    return result


def train_linear_regression(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    """Fit a Linear Regression baseline."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return _evaluate("Linear Regression", model, X_test, y_test, list(X_train.columns))


def train_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    """Fit a Random Forest regressor."""
    model = RandomForestRegressor(
        n_estimators=200, max_depth=12,
        random_state=settings.random_seed, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return _evaluate("Random Forest", model, X_test, y_test, list(X_train.columns))


def train_gradient_boosting(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    """Fit a Gradient Boosting regressor."""
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        random_state=settings.random_seed,
    )
    model.fit(X_train, y_train)
    return _evaluate("Gradient Boosting", model, X_test, y_test, list(X_train.columns))


def get_feature_importance(result: ModelResult) -> pd.DataFrame:
    """Extract feature importances from a fitted model.

    Args:
        result: A ModelResult with a fitted model.

    Returns:
        DataFrame sorted by importance descending.
    """
    model = result.model
    if isinstance(model, LinearRegression):
        importances = np.abs(model.coef_)
    else:
        importances = model.feature_importances_

    return (
        pd.DataFrame({"feature": result.feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
