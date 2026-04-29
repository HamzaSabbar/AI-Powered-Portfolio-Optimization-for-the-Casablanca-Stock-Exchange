from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import coerce_numeric_columns, ensure_parent_directory, ensure_required_columns


REQUIRED_COLUMNS = ["Date", "Ticker", "Close"]
OPTIONAL_NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def load_csv_file(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_all_csv_files(folder_path: str) -> pd.DataFrame:
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder}")

    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {folder}")

    frames = [load_csv_file(str(csv_file)) for csv_file in csv_files]
    combined = pd.concat(frames, ignore_index=True)
    return clean_market_data(combined)


def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Market data is empty.")

    cleaned = df.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    ensure_required_columns(cleaned, REQUIRED_COLUMNS)

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Ticker"] = cleaned["Ticker"].astype(str).str.strip().str.upper()
    cleaned = coerce_numeric_columns(cleaned, OPTIONAL_NUMERIC_COLUMNS)
    cleaned = cleaned.drop_duplicates(subset=["Ticker", "Date"], keep="last")
    cleaned = cleaned.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    available_numeric_columns = [
        column for column in OPTIONAL_NUMERIC_COLUMNS if column in cleaned.columns
    ]
    if available_numeric_columns:
        cleaned[available_numeric_columns] = (
            cleaned.groupby("Ticker", group_keys=False)[available_numeric_columns].ffill()
        )

    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    if cleaned.empty:
        raise ValueError("No valid market rows remain after cleaning.")

    return cleaned.reset_index(drop=True)


def create_price_matrix(df: pd.DataFrame) -> pd.DataFrame:
    ensure_required_columns(df, REQUIRED_COLUMNS)
    price_matrix = (
        df.pivot_table(index="Date", columns="Ticker", values="Close", aggfunc="last")
        .sort_index()
        .sort_index(axis=1)
    )
    return price_matrix


def create_volume_matrix(df: pd.DataFrame) -> pd.DataFrame:
    ensure_required_columns(df, ["Date", "Ticker"])
    if "Volume" not in df.columns:
        dates = pd.Index(sorted(pd.to_datetime(df["Date"]).dropna().unique()), name="Date")
        return pd.DataFrame(index=dates)

    volume_matrix = (
        df.pivot_table(index="Date", columns="Ticker", values="Volume", aggfunc="last")
        .sort_index()
        .sort_index(axis=1)
    )
    return volume_matrix


def save_processed_data(df: pd.DataFrame, path: str) -> None:
    target_path = ensure_parent_directory(path)
    save_index = "Date" not in df.columns and df.index.name is not None
    df.to_csv(target_path, index=save_index)
