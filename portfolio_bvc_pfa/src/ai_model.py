from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS
from src.utils import ensure_required_columns


def _resolve_feature_columns(df: pd.DataFrame) -> list[str]:
    columns = [column for column in FEATURE_COLUMNS if column in df.columns]
    if not columns:
        raise ValueError("No engineered feature columns found for AI scoring.")
    return columns


def split_train_test_time_series(df: pd.DataFrame, test_size: float = 0.3):
    ensure_required_columns(df, ["Date", "Ticker", "target"])
    feature_columns = _resolve_feature_columns(df)

    dataset = df.copy()
    dataset["Date"] = pd.to_datetime(dataset["Date"], errors="coerce")
    dataset = dataset.dropna(subset=["Date", "target"])
    dataset = dataset.dropna(subset=feature_columns)
    dataset = dataset.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    if dataset["target"].nunique() < 2:
        raise ValueError("The target variable needs at least two classes to train a classifier.")

    unique_dates = dataset["Date"].drop_duplicates().sort_values().to_list()
    if len(unique_dates) < 4:
        raise ValueError("Not enough historical dates to build a train/test split.")

    split_index = int(len(unique_dates) * (1.0 - test_size))
    split_index = min(max(split_index, 1), len(unique_dates) - 1)
    split_date = unique_dates[split_index]

    train_df = dataset[dataset["Date"] < split_date]
    test_df = dataset[dataset["Date"] >= split_date]

    if train_df.empty or test_df.empty:
        raise ValueError("Time-series split produced an empty train or test set.")
    if train_df["target"].nunique() < 2:
        raise ValueError("Training data does not contain both target classes.")

    X_train = train_df[feature_columns]
    y_train = train_df["target"].astype(int)
    X_test = test_df[feature_columns]
    y_test = test_df["target"].astype(int)
    return X_train, X_test, y_train, y_test, feature_columns


def train_logistic_regression(X_train, y_train):
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(model, X_test, y_test) -> dict[str, Any]:
    predictions = model.predict(X_test)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    }

    if hasattr(model, "predict_proba") and len(np.unique(y_test)) > 1:
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    else:
        metrics["roc_auc"] = np.nan

    return metrics


def predict_scores(model, latest_features: pd.DataFrame) -> pd.DataFrame:
    ensure_required_columns(latest_features, ["Ticker"])
    feature_columns = _resolve_feature_columns(latest_features)
    scoring_frame = latest_features.dropna(subset=feature_columns).copy()
    if scoring_frame.empty:
        raise ValueError("No valid latest features available for scoring.")

    scores = model.predict_proba(scoring_frame[feature_columns])[:, 1]
    result = scoring_frame[["Ticker"]].copy()
    result["AI_Score"] = scores
    result = result.drop_duplicates(subset=["Ticker"], keep="last")
    return result.sort_values("AI_Score", ascending=False).reset_index(drop=True)


def build_ai_scores(feature_df: pd.DataFrame, model_type: str = "random_forest") -> pd.DataFrame:
    X_train, X_test, y_train, y_test, feature_columns = split_train_test_time_series(feature_df)

    if model_type == "logistic_regression":
        model = train_logistic_regression(X_train, y_train)
    elif model_type == "random_forest":
        model = train_random_forest(X_train, y_train)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    metrics = evaluate_classifier(model, X_test, y_test)

    latest_features = (
        feature_df.sort_values(["Ticker", "Date"])
        .dropna(subset=feature_columns)
        .groupby("Ticker", group_keys=False)
        .tail(1)
        .copy()
    )
    scores = predict_scores(model, latest_features)
    scores.attrs["evaluation_metrics"] = metrics
    scores.attrs["model_type"] = model_type
    return scores

