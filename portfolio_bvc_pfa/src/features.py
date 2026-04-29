from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import ensure_required_columns


FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_20d",
    "ma_20",
    "ma_50",
    "ma_ratio_20_50",
    "momentum_20d",
    "volume_change_20d",
]


def _prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    ensure_required_columns(df, ["Date", "Ticker", "Close"])
    prepared = df.copy()
    prepared["Date"] = pd.to_datetime(prepared["Date"], errors="coerce")
    prepared["Ticker"] = prepared["Ticker"].astype(str).str.strip().str.upper()
    prepared["Close"] = pd.to_numeric(prepared["Close"], errors="coerce")
    if "Volume" in prepared.columns:
        prepared["Volume"] = pd.to_numeric(prepared["Volume"], errors="coerce")
    prepared = prepared.dropna(subset=["Date", "Ticker", "Close"])
    prepared = prepared.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return prepared


def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    grouped_close = result.groupby("Ticker")["Close"]
    result["return_1d"] = grouped_close.pct_change(1)
    result["return_5d"] = grouped_close.pct_change(5)
    result["return_20d"] = grouped_close.pct_change(20)
    return result


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    if "return_1d" not in result.columns:
        result = add_return_features(result)
    result["volatility_20d"] = (
        result.groupby("Ticker")["return_1d"]
        .rolling(window=20, min_periods=20)
        .std()
        .reset_index(level=0, drop=True)
    )
    return result


def add_moving_average_features(df: pd.DataFrame) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    grouped_close = result.groupby("Ticker")["Close"]
    result["ma_20"] = (
        grouped_close.rolling(window=20, min_periods=20).mean().reset_index(level=0, drop=True)
    )
    result["ma_50"] = (
        grouped_close.rolling(window=50, min_periods=50).mean().reset_index(level=0, drop=True)
    )
    result["ma_ratio_20_50"] = result["ma_20"] / result["ma_50"]
    return result


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    grouped_close = result.groupby("Ticker")["Close"]
    result["momentum_20d"] = grouped_close.transform(lambda series: series / series.shift(20) - 1.0)
    return result


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    if "Volume" not in result.columns:
        return result

    result["volume_change_20d"] = result.groupby("Ticker")["Volume"].pct_change(20)
    return result


def create_target(df: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    result = _prepare_feature_frame(df)
    future_close = result.groupby("Ticker")["Close"].shift(-horizon)
    result["future_return_h"] = future_close / result["Close"] - 1.0
    result["target"] = np.where(result["future_return_h"].notna(), (result["future_return_h"] > 0).astype(int), np.nan)
    return result


def build_feature_dataset(df: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    dataset = add_return_features(df)
    dataset = add_volatility_features(dataset)
    dataset = add_moving_average_features(dataset)
    dataset = add_momentum_features(dataset)
    dataset = add_volume_features(dataset)
    dataset = create_target(dataset, horizon=horizon)

    for feature_column in FEATURE_COLUMNS:
        if feature_column not in dataset.columns:
            dataset[feature_column] = np.nan

    dataset = dataset.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return dataset

