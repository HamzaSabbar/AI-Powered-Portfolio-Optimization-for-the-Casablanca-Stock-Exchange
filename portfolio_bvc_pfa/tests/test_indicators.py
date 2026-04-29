import numpy as np
import pandas as pd

from src.indicators import (
    compute_annualized_volatility,
    compute_correlation_matrix,
    compute_daily_returns,
    compute_max_drawdown,
)


def test_daily_returns_are_computed_correctly():
    prices = pd.DataFrame(
        {
            "ATW": [100.0, 110.0, 121.0],
            "BCP": [200.0, 210.0, 220.5],
        },
        index=pd.date_range("2024-01-01", periods=3, freq="D"),
    )

    returns = compute_daily_returns(prices)
    assert np.isclose(returns.iloc[0]["ATW"], 0.10)
    assert np.isclose(returns.iloc[1]["ATW"], 0.10)


def test_correlation_matrix_is_square():
    prices = pd.DataFrame(
        {
            "ATW": [100.0, 102.0, 103.0, 104.0],
            "BCP": [200.0, 201.0, 205.0, 204.0],
            "IAM": [150.0, 151.0, 152.0, 154.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )

    returns = compute_daily_returns(prices)
    correlation_matrix = compute_correlation_matrix(returns)
    assert correlation_matrix.shape[0] == correlation_matrix.shape[1]


def test_annualized_volatility_is_not_negative():
    prices = pd.DataFrame(
        {
            "ATW": [100.0, 102.0, 101.0, 103.0, 105.0],
            "BCP": [80.0, 81.0, 82.0, 80.0, 83.0],
        },
        index=pd.date_range("2024-01-01", periods=5, freq="D"),
    )

    returns = compute_daily_returns(prices)
    volatility = compute_annualized_volatility(returns)
    assert (volatility >= 0).all()


def test_max_drawdown_is_non_positive():
    portfolio_values = pd.Series([10000, 11000, 10500, 12000, 11500, 13000])
    max_drawdown = compute_max_drawdown(portfolio_values)
    assert max_drawdown <= 0

