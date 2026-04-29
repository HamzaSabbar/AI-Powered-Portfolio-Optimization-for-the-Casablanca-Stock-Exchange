from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


BVC_COLORWAY = [
    "#0F2D46",
    "#177E89",
    "#C48B2C",
    "#4B6584",
    "#2A9D8F",
    "#D97D54",
    "#5A9367",
]


def _apply_bvc_theme(figure, height: int = 440):
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.82)",
        colorway=BVC_COLORWAY,
        hovermode="x unified",
        height=height,
        margin=dict(l=20, r=20, t=70, b=20),
        font=dict(
            family="Aptos, Segoe UI, sans-serif",
            size=13,
            color="#102C44",
        ),
        title=dict(
            x=0.0,
            xanchor="left",
            font=dict(
                family="Georgia, serif",
                size=22,
                color="#102C44",
            ),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.0)",
        ),
    )
    figure.update_xaxes(showgrid=True, gridcolor="rgba(15,45,70,0.08)", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="rgba(15,45,70,0.08)", zeroline=False)
    return figure


def plot_price_history(price_matrix: pd.DataFrame):
    long_df = price_matrix.reset_index().melt(id_vars="Date", var_name="Ticker", value_name="Close")
    figure = px.line(
        long_df,
        x="Date",
        y="Close",
        color="Ticker",
        title="Historique des prix",
    )
    figure.update_layout(legend_title_text="Action")
    return _apply_bvc_theme(figure)


def plot_cumulative_returns(cumulative_returns: pd.DataFrame):
    long_df = cumulative_returns.reset_index().melt(
        id_vars="Date",
        var_name="Ticker",
        value_name="Cumulative Return",
    )
    figure = px.line(
        long_df,
        x="Date",
        y="Cumulative Return",
        color="Ticker",
        title="Rendements cumules",
    )
    figure.update_yaxes(tickformat=".0%")
    return _apply_bvc_theme(figure)


def plot_correlation_matrix(correlation_matrix: pd.DataFrame):
    figure = go.Figure(
        data=[
            go.Heatmap(
                z=correlation_matrix.values,
                x=correlation_matrix.columns,
                y=correlation_matrix.index,
                zmin=-1,
                zmax=1,
                colorscale=[
                    [0.0, "#A63D40"],
                    [0.5, "#F7F3EC"],
                    [1.0, "#177E89"],
                ],
                colorbar=dict(title="Correlation"),
            )
        ]
    )
    figure.update_layout(title="Matrice de correlation")
    return _apply_bvc_theme(figure, height=500)


def plot_portfolio_weights(weights: pd.Series):
    weights_df = weights.sort_values(ascending=False).reset_index()
    weights_df.columns = ["Ticker", "Weight"]
    figure = px.bar(
        weights_df,
        x="Ticker",
        y="Weight",
        text="Weight",
        color="Weight",
        color_continuous_scale=["#D9B870", "#0F2D46"],
        title="Repartition du portefeuille",
    )
    figure.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
        marker_line_color="rgba(15,45,70,0.12)",
        marker_line_width=1,
    )
    figure.update_layout(coloraxis_showscale=False)
    figure.update_yaxes(tickformat=".0%")
    return _apply_bvc_theme(figure)


def plot_strategy_comparison(strategy_values: pd.DataFrame):
    plot_df = strategy_values.reset_index().melt(
        id_vars=strategy_values.index.name or "index",
        var_name="Strategy",
        value_name="Portfolio Value",
    )
    x_column = strategy_values.index.name or "index"
    figure = px.line(
        plot_df,
        x=x_column,
        y="Portfolio Value",
        color="Strategy",
        title="Evolution des strategies",
    )
    figure.update_traces(line=dict(width=3))
    figure.update_layout(xaxis_title="Date", yaxis_title="Valeur du portefeuille")
    return _apply_bvc_theme(figure)


def plot_monte_carlo_simulations(simulations: pd.DataFrame):
    displayed_columns = simulations.columns[: min(80, len(simulations.columns))]
    plot_df = simulations[displayed_columns]
    figure = go.Figure()

    for column in plot_df.columns:
        figure.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df[column],
                mode="lines",
                line=dict(width=1, color="rgba(23,126,137,0.14)"),
                opacity=0.35,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    percentiles = np.quantile(simulations.to_numpy(), q=[0.05, 0.50, 0.95], axis=1)
    mean_path = simulations.mean(axis=1)

    figure.add_trace(
        go.Scatter(
            x=simulations.index,
            y=percentiles[0],
            mode="lines",
            name="Pessimiste 5%",
            line=dict(color="rgba(166,61,64,0.85)", dash="dot", width=2),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=simulations.index,
            y=percentiles[2],
            mode="lines",
            name="Optimiste 95%",
            line=dict(color="rgba(23,126,137,0.85)", dash="dot", width=2),
            fill="tonexty",
            fillcolor="rgba(23,126,137,0.10)",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=simulations.index,
            y=percentiles[1],
            mode="lines",
            name="Mediane 50%",
            line=dict(color="#0F2D46", width=3),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=simulations.index,
            y=mean_path,
            mode="lines",
            name="Moyenne",
            line=dict(color="#C48B2C", width=2.5),
        )
    )

    figure.update_layout(
        title="Simulation Monte Carlo",
        xaxis_title="Jour",
        yaxis_title="Valeur du portefeuille",
    )
    return _apply_bvc_theme(figure, height=500)


def plot_ai_scores(ai_scores: pd.DataFrame):
    figure = px.bar(
        ai_scores.sort_values("AI_Score", ascending=False),
        x="Ticker",
        y="AI_Score",
        text="AI_Score",
        color="AI_Score",
        color_continuous_scale=["#D97D54", "#0F2D46"],
        title="Scores d'attractivite IA",
    )
    figure.update_layout(coloraxis_showscale=False)
    figure.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    figure.update_yaxes(range=[0, 1], tickformat=".0%")
    return _apply_bvc_theme(figure)
