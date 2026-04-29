from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def ensure_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing_columns))
        )


def coerce_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    result = df.copy()
    for column in columns:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def safe_series(data: pd.Series | np.ndarray | list[float], index: Iterable[str]) -> pd.Series:
    series = pd.Series(data, index=index, dtype=float)
    return series.replace([np.inf, -np.inf], np.nan)


def ensure_parent_directory(path: str | Path) -> Path:
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    return target_path


def format_percentage(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.2%}"

