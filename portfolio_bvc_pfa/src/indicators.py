from __future__ import annotations

import numpy as np
import pandas as pd


def compute_daily_returns(price_matrix: pd.DataFrame) -> pd.DataFrame:
    if price_matrix.empty:
        raise ValueError("Price matrix is empty.")
    return price_matrix.sort_index().pct_change().dropna(how="all")


def compute_cumulative_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    return (1.0 + returns).cumprod() - 1.0


def compute_annualized_returns(
    returns: pd.DataFrame, trading_days: int = 252
) -> pd.Series:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    return returns.mean() * trading_days


def compute_annualized_volatility(
    returns: pd.DataFrame, trading_days: int = 252
) -> pd.Series:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    volatility = returns.std(ddof=1) * np.sqrt(trading_days)
    return volatility.clip(lower=0.0)


def compute_covariance_matrix(
    returns: pd.DataFrame, trading_days: int = 252
) -> pd.DataFrame:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    return returns.cov() * trading_days


def compute_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    return returns.corr()


def compute_drawdown(portfolio_values: pd.Series) -> pd.Series:
    if portfolio_values.empty:
        raise ValueError("Portfolio values are empty.")
    running_max = portfolio_values.cummax()
    return portfolio_values / running_max - 1.0


def compute_max_drawdown(portfolio_values: pd.Series) -> float:
    drawdown = compute_drawdown(portfolio_values)
    return float(drawdown.min())


def compute_sharpe_ratio(
    portfolio_return: float,
    portfolio_volatility: float,
    risk_free_rate: float = 0.0,
) -> float:
    if portfolio_volatility <= 0 or np.isnan(portfolio_volatility):
        return 0.0
    return float((portfolio_return - risk_free_rate) / portfolio_volatility)

