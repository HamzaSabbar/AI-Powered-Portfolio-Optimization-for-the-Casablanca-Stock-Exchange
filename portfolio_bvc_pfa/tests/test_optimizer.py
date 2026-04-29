import numpy as np
import pandas as pd

from src.optimizer import optimize_portfolio


def test_optimize_portfolio_respects_constraints():
    expected_returns = pd.Series({"ATW": 0.12, "BCP": 0.09, "IAM": 0.08, "AKT": 0.11})
    covariance_matrix = pd.DataFrame(
        [
            [0.040, 0.010, 0.008, 0.012],
            [0.010, 0.030, 0.007, 0.009],
            [0.008, 0.007, 0.025, 0.006],
            [0.012, 0.009, 0.006, 0.045],
        ],
        index=expected_returns.index,
        columns=expected_returns.index,
    )
    ai_scores = pd.Series({"ATW": 0.62, "BCP": 0.55, "IAM": 0.48, "AKT": 0.71})

    result = optimize_portfolio(
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        ai_scores=ai_scores,
        risk_profile="Equilibre",
        max_weight=0.40,
        use_ai=True,
    )

    weights = result["weights"]
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= -1e-9).all()
    assert (weights <= 0.40 + 1e-8).all()
    assert result["success"] is True


def test_optimize_portfolio_returns_complete_dictionary():
    expected_returns = pd.Series({"ATW": 0.10, "BCP": 0.11, "IAM": 0.09, "AKT": 0.08})
    covariance_matrix = pd.DataFrame(
        np.eye(4) * 0.03,
        index=expected_returns.index,
        columns=expected_returns.index,
    )

    result = optimize_portfolio(
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        max_weight=0.50,
        use_ai=False,
    )

    expected_keys = {"weights", "expected_return", "volatility", "sharpe_ratio", "success", "message"}
    assert expected_keys.issubset(result.keys())

