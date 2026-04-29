from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import DEFAULT_AI_SCORE_WEIGHT, DEFAULT_MAX_WEIGHT, DEFAULT_RISK_PROFILE, RISK_PROFILES
from src.indicators import compute_sharpe_ratio


def portfolio_return(weights: np.ndarray, expected_returns: np.ndarray) -> float:
    return float(np.dot(weights, expected_returns))


def portfolio_volatility(weights: np.ndarray, covariance_matrix: np.ndarray) -> float:
    variance = float(weights.T @ covariance_matrix @ weights)
    return float(np.sqrt(max(variance, 0.0)))


def portfolio_score(weights: np.ndarray, ai_scores: np.ndarray) -> float:
    return float(np.dot(weights, ai_scores))


def objective_function(
    weights,
    expected_returns,
    covariance_matrix,
    ai_scores=None,
    risk_aversion=5.0,
    ai_weight=0.0,
):
    expected_portfolio_return = portfolio_return(weights, expected_returns)
    variance = float(weights.T @ covariance_matrix @ weights)
    ai_component = portfolio_score(weights, ai_scores) if ai_scores is not None else 0.0
    objective_value = expected_portfolio_return - risk_aversion * variance + ai_weight * ai_component
    return -objective_value


def _build_initial_weights(n_assets: int, max_weight: float) -> np.ndarray:
    weights = np.zeros(n_assets, dtype=float)
    remaining = 1.0
    for index in range(n_assets):
        allocation = min(max_weight, remaining / max(n_assets - index, 1))
        weights[index] = allocation
        remaining -= allocation
    if remaining > 1e-10:
        for index in range(n_assets):
            available_room = max_weight - weights[index]
            if available_room <= 0:
                continue
            delta = min(available_room, remaining)
            weights[index] += delta
            remaining -= delta
            if remaining <= 1e-10:
                break
    return weights


def optimize_portfolio(
    expected_returns,
    covariance_matrix,
    ai_scores=None,
    risk_profile="Equilibre",
    max_weight=0.25,
    use_ai=True,
) -> dict:
    expected_returns_series = pd.Series(expected_returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if expected_returns_series.empty:
        raise ValueError("Expected returns are empty after cleaning.")

    covariance_df = pd.DataFrame(covariance_matrix, index=expected_returns_series.index, columns=expected_returns_series.index)
    covariance_df = covariance_df.loc[expected_returns_series.index, expected_returns_series.index].fillna(0.0)

    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in the interval (0, 1].")

    n_assets = len(expected_returns_series)
    if n_assets * max_weight < 1.0 - 1e-9:
        raise ValueError(
            "The max_weight constraint is infeasible for the number of selected assets. "
            "Increase max_weight or reduce the number of assets."
        )

    risk_aversion = RISK_PROFILES.get(risk_profile, RISK_PROFILES[DEFAULT_RISK_PROFILE])
    tickers = expected_returns_series.index.to_list()
    ai_weight = DEFAULT_AI_SCORE_WEIGHT if use_ai and ai_scores is not None else 0.0

    if ai_scores is not None:
        ai_scores_series = pd.Series(ai_scores, dtype=float).reindex(tickers).fillna(0.5)
    else:
        ai_scores_series = pd.Series(np.zeros(n_assets), index=tickers, dtype=float)

    expected_returns_array = expected_returns_series.to_numpy()
    covariance_array = covariance_df.to_numpy()
    ai_scores_array = ai_scores_series.to_numpy()

    initial_weights = _build_initial_weights(n_assets, max_weight)
    bounds = tuple((0.0, max_weight) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},)

    optimization = minimize(
        objective_function,
        x0=initial_weights,
        args=(expected_returns_array, covariance_array, ai_scores_array, risk_aversion, ai_weight),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    optimized_weights = optimization.x if optimization.success else initial_weights
    optimized_weights = np.clip(optimized_weights, 0.0, max_weight)
    optimized_weights = optimized_weights / optimized_weights.sum()

    expected_portfolio_return = portfolio_return(optimized_weights, expected_returns_array)
    expected_portfolio_volatility = portfolio_volatility(optimized_weights, covariance_array)
    sharpe_ratio = compute_sharpe_ratio(expected_portfolio_return, expected_portfolio_volatility)

    return {
        "weights": pd.Series(optimized_weights, index=tickers, name="Weight"),
        "expected_return": float(expected_portfolio_return),
        "volatility": float(expected_portfolio_volatility),
        "sharpe_ratio": float(sharpe_ratio),
        "success": bool(optimization.success),
        "message": str(optimization.message),
    }


def build_equal_weight_portfolio(tickers: list) -> dict:
    if not tickers:
        raise ValueError("At least one ticker is required to build an equal-weight portfolio.")
    weight = 1.0 / len(tickers)
    weights = pd.Series(weight, index=sorted(tickers), name="Weight")
    return {
        "weights": weights,
        "success": True,
        "message": "Equal-weight portfolio built successfully.",
    }

