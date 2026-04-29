from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS


def run_monte_carlo_simulation(
    initial_value: float,
    expected_return: float,
    volatility: float,
    horizon_days: int = 252,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    if initial_value <= 0:
        raise ValueError("initial_value must be strictly positive.")
    if horizon_days <= 0 or n_simulations <= 0:
        raise ValueError("horizon_days and n_simulations must be strictly positive.")
    if volatility < 0:
        raise ValueError("volatility cannot be negative.")

    rng = np.random.default_rng(random_state)
    drift = (expected_return - 0.5 * (volatility ** 2)) / TRADING_DAYS
    diffusion = volatility / np.sqrt(TRADING_DAYS)
    shocks = rng.normal(loc=drift, scale=diffusion, size=(horizon_days, n_simulations))
    growth_factors = np.exp(shocks)

    paths = np.empty((horizon_days + 1, n_simulations), dtype=float)
    paths[0, :] = initial_value
    paths[1:, :] = initial_value * np.cumprod(growth_factors, axis=0)

    columns = [f"Simulation_{index + 1}" for index in range(n_simulations)]
    simulations = pd.DataFrame(paths, columns=columns)
    simulations.index.name = "Day"
    return simulations


def summarize_simulation(simulations: pd.DataFrame) -> dict:
    if simulations.empty:
        raise ValueError("Simulation output is empty.")

    final_values = simulations.iloc[-1]
    initial_value = float(simulations.iloc[0, 0])
    summary = {
        "mean_final_value": float(final_values.mean()),
        "pessimistic_5pct": float(final_values.quantile(0.05)),
        "median_50pct": float(final_values.quantile(0.50)),
        "optimistic_95pct": float(final_values.quantile(0.95)),
        "probability_of_gain": float((final_values > initial_value).mean()),
    }
    return summary

