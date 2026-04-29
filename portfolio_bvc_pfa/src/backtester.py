from __future__ import annotations

import pandas as pd

from src.config import TRADING_DAYS
from src.indicators import compute_max_drawdown, compute_sharpe_ratio


def compute_portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    if returns.empty:
        raise ValueError("Returns data is empty.")
    if weights.empty:
        raise ValueError("Weights are empty.")

    aligned_tickers = [ticker for ticker in weights.index if ticker in returns.columns]
    if not aligned_tickers:
        raise ValueError("No overlap between portfolio weights and returns columns.")

    normalized_weights = weights.loc[aligned_tickers].astype(float)
    normalized_weights = normalized_weights / normalized_weights.sum()
    aligned_returns = returns[aligned_tickers].fillna(0.0)
    portfolio_returns = aligned_returns.mul(normalized_weights, axis=1).sum(axis=1)
    portfolio_returns.name = "Portfolio_Return"
    return portfolio_returns


def compute_portfolio_values(
    portfolio_returns: pd.Series, initial_value: float = 10000
) -> pd.Series:
    if portfolio_returns.empty:
        raise ValueError("Portfolio returns are empty.")
    portfolio_values = initial_value * (1.0 + portfolio_returns).cumprod()
    portfolio_values.name = "Portfolio_Value"
    return portfolio_values


def backtest_strategy(
    returns: pd.DataFrame, weights: pd.Series, initial_value: float = 10000
) -> dict:
    portfolio_returns = compute_portfolio_returns(returns, weights)
    portfolio_values = compute_portfolio_values(portfolio_returns, initial_value=initial_value)

    cumulative_return = float((1.0 + portfolio_returns).prod() - 1.0)
    annualized_return = float(portfolio_returns.mean() * TRADING_DAYS)
    annualized_volatility = float(portfolio_returns.std(ddof=1) * (TRADING_DAYS ** 0.5))
    sharpe_ratio = compute_sharpe_ratio(annualized_return, annualized_volatility)
    max_drawdown = compute_max_drawdown(portfolio_values)
    final_value = float(portfolio_values.iloc[-1])

    return {
        "portfolio_returns": portfolio_returns,
        "portfolio_values": portfolio_values,
        "cumulative_return": cumulative_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "final_value": final_value,
    }


def compare_strategies(
    returns: pd.DataFrame, strategies: dict, initial_value: float = 10000
) -> pd.DataFrame:
    rows = []
    strategy_values = {}

    for strategy_name, strategy_weights in strategies.items():
        result = backtest_strategy(returns, strategy_weights, initial_value=initial_value)
        rows.append(
            {
                "Strategy": strategy_name,
                "Cumulative Return": result["cumulative_return"],
                "Annualized Return": result["annualized_return"],
                "Annualized Volatility": result["annualized_volatility"],
                "Sharpe Ratio": result["sharpe_ratio"],
                "Max Drawdown": result["max_drawdown"],
                "Final Portfolio Value": result["final_value"],
            }
        )
        strategy_values[strategy_name] = result["portfolio_values"]

    comparison = pd.DataFrame(rows).set_index("Strategy")
    comparison.attrs["strategy_values"] = pd.DataFrame(strategy_values)
    return comparison

