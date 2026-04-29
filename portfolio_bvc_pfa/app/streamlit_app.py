from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.ai_model import build_ai_scores
from src.backtester import compare_strategies
from src.config import (
    ACADEMIC_DISCLAIMER,
    DEFAULT_INITIAL_VALUE,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_N_SIMULATIONS,
    DEFAULT_RISK_PROFILE,
    DEFAULT_SIMULATION_HORIZON,
    DEFAULT_TARGET_HORIZON,
    DEFAULT_USE_AI,
    RAW_DATA_DIR,
    RISK_PROFILES,
)
from src.data_loader import clean_market_data, create_price_matrix, load_all_csv_files
from src.features import build_feature_dataset
from src.indicators import (
    compute_annualized_returns,
    compute_annualized_volatility,
    compute_correlation_matrix,
    compute_covariance_matrix,
    compute_cumulative_returns,
    compute_daily_returns,
)
from src.optimizer import build_equal_weight_portfolio, optimize_portfolio
from src.plots import (
    plot_ai_scores,
    plot_correlation_matrix,
    plot_cumulative_returns,
    plot_monte_carlo_simulations,
    plot_portfolio_weights,
    plot_price_history,
    plot_strategy_comparison,
)
from src.simulator import run_monte_carlo_simulation, summarize_simulation


PLOT_CONFIG = {"displaylogo": False, "responsive": True}

st.set_page_config(
    page_title="Portfolio BVC - PFA",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Fraunces:wght@600;700&display=swap');

        :root {
            --ink: #102c44;
            --teal: #177e89;
            --gold: #c48b2c;
            --sand: #f4ede2;
            --panel: rgba(255, 251, 245, 0.86);
            --line: rgba(16, 44, 68, 0.10);
            --muted: #536879;
            --shadow: 0 18px 40px rgba(16, 44, 68, 0.08);
        }

        .stApp {
            background:
                radial-gradient(circle at top right, rgba(196, 139, 44, 0.16), transparent 26%),
                radial-gradient(circle at left 15%, rgba(23, 126, 137, 0.10), transparent 25%),
                linear-gradient(180deg, #f8f4ee 0%, #fcfbf8 56%, #f2ece3 100%);
        }

        html, body, [class*="css"] {
            font-family: "Manrope", "Trebuchet MS", sans-serif;
            color: var(--ink);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        section[data-testid="stSidebar"] > div {
            background: linear-gradient(180deg, #102c44 0%, #153e57 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] * {
            color: #f7f4ee !important;
        }

        .sidebar-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 20px;
            padding: 1rem 1rem 0.85rem 1rem;
            margin-bottom: 1rem;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
        }

        .hero-card {
            background: linear-gradient(135deg, #102c44 0%, #1b5b63 54%, #c48b2c 130%);
            border-radius: 28px;
            padding: 2rem 2rem 1.7rem 2rem;
            color: #ffffff;
            box-shadow: 0 24px 50px rgba(16, 44, 68, 0.16);
            margin-bottom: 1.2rem;
        }

        .hero-eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.78rem;
            opacity: 0.85;
            margin-bottom: 0.7rem;
        }

        .hero-title {
            font-family: "Fraunces", "Georgia", serif;
            font-size: 2.45rem;
            line-height: 1.08;
            margin-bottom: 0.8rem;
            max-width: 760px;
        }

        .hero-copy {
            font-size: 1rem;
            line-height: 1.7;
            max-width: 820px;
            opacity: 0.96;
            margin-bottom: 1.1rem;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 0.6rem;
        }

        .hero-badge {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            padding: 0.45rem 0.85rem;
            font-size: 0.88rem;
        }

        .metric-panel, .insight-panel, .section-panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 22px;
            box-shadow: var(--shadow);
        }

        .metric-panel {
            padding: 1rem 1rem 0.95rem 1rem;
            min-height: 132px;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.55rem;
        }

        .metric-value {
            color: var(--ink);
            font-size: 1.6rem;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 0.4rem;
        }

        .metric-note {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.45;
        }

        .section-panel {
            padding: 1.15rem 1.2rem;
            margin-bottom: 1rem;
        }

        .section-kicker {
            color: var(--gold);
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.76rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }

        .section-title {
            font-family: "Fraunces", "Georgia", serif;
            font-size: 1.5rem;
            color: var(--ink);
            margin-bottom: 0.4rem;
        }

        .section-copy {
            color: var(--muted);
            line-height: 1.65;
            font-size: 0.98rem;
            margin-bottom: 0;
        }

        .insight-panel {
            padding: 1.2rem;
        }

        .insight-title {
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.55rem;
            color: var(--ink);
        }

        .insight-copy {
            font-size: 0.96rem;
            color: var(--muted);
            line-height: 1.65;
            margin-bottom: 0;
        }

        .process-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
        }

        .process-step {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1rem;
            min-height: 138px;
        }

        .process-index {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: rgba(23, 126, 137, 0.12);
            color: var(--teal);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            margin-bottom: 0.7rem;
        }

        .process-title {
            font-weight: 800;
            color: var(--ink);
            margin-bottom: 0.4rem;
        }

        .process-copy {
            font-size: 0.92rem;
            color: var(--muted);
            line-height: 1.55;
        }

        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.74);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            box-shadow: 0 12px 28px rgba(16, 44, 68, 0.06);
        }

        div[data-testid="stDataFrame"],
        div[data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.60);
            border: 1px solid var(--line);
            border-radius: 20px;
            padding: 0.35rem;
            box-shadow: 0 12px 28px rgba(16, 44, 68, 0.05);
        }

        button[data-baseweb="tab"] {
            border-radius: 999px;
            border: 1px solid var(--line);
            background: rgba(255, 255, 255, 0.66);
            padding: 0.45rem 1rem;
            color: var(--ink);
            font-weight: 700;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: #102c44;
            color: #ffffff;
            border-color: #102c44;
        }

        div[role="tablist"] {
            gap: 0.55rem;
            margin-bottom: 1rem;
        }

        .stAlert {
            border-radius: 18px;
        }

        @media (max-width: 1100px) {
            .process-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 720px) {
            .hero-title {
                font-size: 1.8rem;
            }

            .process-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_market_dataset() -> pd.DataFrame:
    raw_data = load_all_csv_files(str(RAW_DATA_DIR))
    return clean_market_data(raw_data)


def _format_percentage(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}%}"


def _format_currency(value: float, decimals: int = 0) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f} MAD"


def _format_integer(value: int | float) -> str:
    return f"{int(value):,}"


def _format_metric_table(series: pd.Series, column_name: str) -> pd.DataFrame:
    return series.sort_values(ascending=False).rename(column_name).to_frame()


def _render_metric_panels(cards: list[dict[str, str]]) -> None:
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="metric-panel">
                    <div class="metric-label">{card['label']}</div>
                    <div class="metric-value">{card['value']}</div>
                    <div class="metric-note">{card['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_section_header(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-panel">
            <div class="section-kicker">{kicker}</div>
            <div class="section-title">{title}</div>
            <p class="section-copy">{copy}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(
    budget: float,
    risk_profile: str,
    max_weight: float,
    selected_tickers: list[str],
    use_ai: bool,
) -> None:
    ai_mode = "Score IA active" if use_ai else "Score IA visible, mais non integre"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">Bourse de Casablanca · Optimisation de portefeuille</div>
            <div class="hero-title">Aide a la decision d'investissement sous contraintes pour une soutenance claire et presentable.</div>
            <div class="hero-copy">
                Cette interface synthese le pipeline complet du projet: chargement des donnees,
                calcul des indicateurs, scoring IA, allocation optimale, comparaison de strategies
                et simulation Monte Carlo. L'objectif est academique et demonstratif.
            </div>
            <div class="hero-badges">
                <span class="hero-badge">Budget: {_format_currency(budget)}</span>
                <span class="hero-badge">Profil: {risk_profile}</span>
                <span class="hero-badge">Poids max: {_format_percentage(max_weight, 0)}</span>
                <span class="hero-badge">Actions selectionnees: {len(selected_tickers)}</span>
                <span class="hero-badge">{ai_mode}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_process_overview() -> None:
    st.markdown(
        """
        <div class="process-grid">
            <div class="process-step">
                <div class="process-index">1</div>
                <div class="process-title">Preparation des donnees</div>
                <div class="process-copy">Chargement des CSV, nettoyage, controle des colonnes minimales et creation de la matrice de prix.</div>
            </div>
            <div class="process-step">
                <div class="process-index">2</div>
                <div class="process-title">Analyse et score IA</div>
                <div class="process-copy">Rendements, volatilites, correlations et variables techniques alimentees dans un modele Random Forest.</div>
            </div>
            <div class="process-step">
                <div class="process-index">3</div>
                <div class="process-title">Optimisation sous contraintes</div>
                <div class="process-copy">Recherche d'une allocation respectant la somme des poids, l'absence de vente a decouvert et le poids maximal par action.</div>
            </div>
            <div class="process-step">
                <div class="process-index">4</div>
                <div class="process-title">Evaluation des strategies</div>
                <div class="process-copy">Comparaison historique et simulation Monte Carlo pour transformer les calculs en support de decision presentable.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_analysis(filtered_market_data: pd.DataFrame, use_ai_scores: bool) -> dict:
    price_matrix = create_price_matrix(filtered_market_data).ffill().dropna(how="all")
    returns = compute_daily_returns(price_matrix)
    cumulative_returns = compute_cumulative_returns(returns)
    annualized_returns = compute_annualized_returns(returns)
    annualized_volatility = compute_annualized_volatility(returns)
    covariance_matrix = compute_covariance_matrix(returns)
    correlation_matrix = compute_correlation_matrix(returns)

    feature_dataset = build_feature_dataset(filtered_market_data, horizon=DEFAULT_TARGET_HORIZON)
    ai_scores_df = None
    ai_error = None
    if use_ai_scores:
        try:
            ai_scores_df = build_ai_scores(feature_dataset, model_type="random_forest")
        except Exception as exc:  # pragma: no cover - Streamlit fallback path
            ai_error = str(exc)

    return {
        "price_matrix": price_matrix,
        "returns": returns,
        "cumulative_returns": cumulative_returns,
        "annualized_returns": annualized_returns,
        "annualized_volatility": annualized_volatility,
        "covariance_matrix": covariance_matrix,
        "correlation_matrix": correlation_matrix,
        "feature_dataset": feature_dataset,
        "ai_scores_df": ai_scores_df,
        "ai_error": ai_error,
    }


def _build_recommendation_text(
    weights: pd.Series,
    selected_portfolio_label: str,
    risk_profile: str,
    use_ai: bool,
) -> str:
    top_allocations = weights.sort_values(ascending=False).head(3)
    leaders = ", ".join(
        f"{ticker} ({_format_percentage(weight, 0)})" for ticker, weight in top_allocations.items()
    )
    ai_sentence = (
        "Le score IA a ete retenu comme signal complementaire dans l'allocation finale."
        if use_ai and "IA" in selected_portfolio_label
        else "Le score IA reste un outil d'analyse complementaire et n'a pas pilote la recommandation finale."
    )
    return (
        f"Selon les donnees historiques analysees, le profil de risque {risk_profile.lower()} et les "
        f"contraintes definies, le systeme retient une strategie {selected_portfolio_label.lower()} "
        f"avec une allocation prioritaire vers {leaders}. {ai_sentence} Cette recommandation est "
        "produite a des fins academiques et ne constitue pas un conseil financier professionnel."
    )


_inject_styles()

try:
    market_data = load_market_dataset()
except Exception as exc:
    st.error(f"Impossible de charger les donnees de marche: {exc}")
    st.stop()

market_data["Date"] = pd.to_datetime(market_data["Date"], errors="coerce")
ticker_options = sorted(market_data["Ticker"].unique().tolist())

st.sidebar.markdown(
    """
    <div class="sidebar-card">
        <div style="font-weight:800; font-size:1.05rem; margin-bottom:0.35rem;">Portfolio BVC · PFA</div>
        <div style="font-size:0.93rem; line-height:1.6; opacity:0.92;">
            Scenario d'aide a la decision academique pour la soutenance: allocation, risque, score IA et simulation.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Parametres utilisateur")
budget = st.sidebar.number_input(
    "Budget d'investissement",
    min_value=1000.0,
    value=float(DEFAULT_INITIAL_VALUE),
    step=1000.0,
    help="Montant theorique utilise pour convertir les poids en montants investis.",
)
risk_profile = st.sidebar.selectbox(
    "Profil de risque",
    options=list(RISK_PROFILES.keys()),
    index=list(RISK_PROFILES.keys()).index(DEFAULT_RISK_PROFILE),
    help="Plus le profil est prudent, plus l'optimisation penalise la variance du portefeuille.",
)
max_weight = st.sidebar.slider(
    "Poids maximal par action",
    min_value=0.05,
    max_value=1.0,
    value=float(DEFAULT_MAX_WEIGHT),
    step=0.05,
)
simulation_horizon = st.sidebar.number_input(
    "Horizon de simulation (jours)",
    min_value=30,
    max_value=756,
    value=int(DEFAULT_SIMULATION_HORIZON),
    step=21,
)
n_simulations = st.sidebar.number_input(
    "Nombre de simulations",
    min_value=100,
    max_value=5000,
    value=int(DEFAULT_N_SIMULATIONS),
    step=100,
)
selected_tickers = st.sidebar.multiselect(
    "Actions a inclure",
    options=ticker_options,
    default=ticker_options[: min(5, len(ticker_options))],
)
use_ai = st.sidebar.checkbox("Utiliser le score IA dans l'optimisation", value=DEFAULT_USE_AI)

st.sidebar.markdown(
    """
    <div class="sidebar-card">
        <div style="font-weight:700; margin-bottom:0.25rem;">Cadre du projet</div>
        <div style="font-size:0.9rem; line-height:1.55; opacity:0.90;">
            Les resultats reposent sur des donnees historiques et servent uniquement de support academique.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if len(selected_tickers) < 2:
    st.error("Veuillez selectionner au moins deux actions pour lancer l'analyse.")
    st.stop()

if len(selected_tickers) * max_weight < 1.0:
    st.error(
        "La contrainte de poids maximal est infaisable pour le nombre d'actions selectionnees. "
        "Augmentez le poids maximal ou reduisez le nombre d'actions."
    )
    st.stop()

filtered_market_data = market_data[market_data["Ticker"].isin(selected_tickers)].copy()
if filtered_market_data.empty:
    st.error("Aucune donnee disponible pour la selection actuelle.")
    st.stop()

analysis = _build_analysis(filtered_market_data, use_ai_scores=True)
price_matrix = analysis["price_matrix"]
returns = analysis["returns"]
cumulative_returns = analysis["cumulative_returns"]
annualized_returns = analysis["annualized_returns"]
annualized_volatility = analysis["annualized_volatility"]
covariance_matrix = analysis["covariance_matrix"]
correlation_matrix = analysis["correlation_matrix"]
ai_scores_df = analysis["ai_scores_df"]
ai_error = analysis["ai_error"]

selected_expected_returns = annualized_returns.reindex(selected_tickers).dropna()
selected_covariance_matrix = covariance_matrix.reindex(
    index=selected_expected_returns.index,
    columns=selected_expected_returns.index,
).fillna(0.0)

excluded_tickers = [ticker for ticker in selected_tickers if ticker not in selected_expected_returns.index]
if len(selected_expected_returns) < 2:
    st.error("Le nombre d'actions avec un historique exploitable est insuffisant pour optimiser un portefeuille.")
    st.stop()

equal_weight_result = build_equal_weight_portfolio(selected_expected_returns.index.tolist())
optimized_without_ai = optimize_portfolio(
    expected_returns=selected_expected_returns,
    covariance_matrix=selected_covariance_matrix,
    ai_scores=None,
    risk_profile=risk_profile,
    max_weight=max_weight,
    use_ai=False,
)

optimized_with_ai = None
if ai_scores_df is not None:
    optimized_with_ai = optimize_portfolio(
        expected_returns=selected_expected_returns,
        covariance_matrix=selected_covariance_matrix,
        ai_scores=ai_scores_df.set_index("Ticker")["AI_Score"],
        risk_profile=risk_profile,
        max_weight=max_weight,
        use_ai=True,
    )

selected_portfolio = optimized_without_ai
selected_portfolio_label = "Optimise sans IA"
if use_ai and optimized_with_ai is not None and optimized_with_ai["success"]:
    selected_portfolio = optimized_with_ai
    selected_portfolio_label = "Optimise avec IA"

weights = selected_portfolio["weights"].sort_values(ascending=False)
allocation_df = pd.DataFrame(
    {
        "Poids": weights,
        "Montant investi (MAD)": weights * budget,
    }
)
if ai_scores_df is not None:
    allocation_df = allocation_df.join(ai_scores_df.set_index("Ticker"), how="left")

strategy_weights = {
    "Portefeuille equipondere": equal_weight_result["weights"],
    "Optimise sans IA": optimized_without_ai["weights"],
}
if optimized_with_ai is not None and optimized_with_ai["success"]:
    strategy_weights["Optimise avec IA"] = optimized_with_ai["weights"]

strategy_comparison = compare_strategies(returns, strategy_weights, initial_value=budget)
strategy_values = strategy_comparison.attrs["strategy_values"]

simulation_result = run_monte_carlo_simulation(
    initial_value=budget,
    expected_return=selected_portfolio["expected_return"],
    volatility=selected_portfolio["volatility"],
    horizon_days=int(simulation_horizon),
    n_simulations=int(n_simulations),
    random_state=42,
)
simulation_summary = summarize_simulation(simulation_result)

analysis_start = filtered_market_data["Date"].min()
analysis_end = filtered_market_data["Date"].max()
best_return_ticker = annualized_returns.idxmax()
best_return_value = annualized_returns.max()
ai_top_ticker = ai_scores_df.iloc[0]["Ticker"] if ai_scores_df is not None else "N/A"
ai_top_score = ai_scores_df.iloc[0]["AI_Score"] if ai_scores_df is not None else float("nan")
best_strategy_by_value = strategy_comparison["Final Portfolio Value"].idxmax()
best_strategy_by_sharpe = strategy_comparison["Sharpe Ratio"].idxmax()

_render_hero(
    budget=budget,
    risk_profile=risk_profile,
    max_weight=max_weight,
    selected_tickers=selected_tickers,
    use_ai=use_ai,
)
st.warning(ACADEMIC_DISCLAIMER)

summary_cards = [
    {
        "label": "Actions retenues",
        "value": _format_integer(len(selected_expected_returns)),
        "note": f"Univers analyse du {analysis_start.date()} au {analysis_end.date()}",
    },
    {
        "label": "Meilleur rendement historique",
        "value": best_return_ticker,
        "note": _format_percentage(best_return_value),
    },
    {
        "label": "Mode de recommandation",
        "value": selected_portfolio_label,
        "note": f"Rendement attendu: {_format_percentage(selected_portfolio['expected_return'])}",
    },
    {
        "label": "Top score IA",
        "value": ai_top_ticker,
        "note": _format_percentage(ai_top_score) if ai_scores_df is not None else "Score indisponible",
    },
]
_render_metric_panels(summary_cards)

tab_overview, tab_market, tab_ai, tab_portfolio, tab_strategies, tab_simulation, tab_recommendation = st.tabs(
    [
        "Vue d'ensemble",
        "Donnees & indicateurs",
        "Score IA",
        "Portefeuille",
        "Strategies",
        "Simulation",
        "Recommandation",
    ]
)

with tab_overview:
    _render_section_header(
        "Synthese",
        "Une vue executifve du scenario d'investissement",
        "Cette premiere lecture sert a raconter la logique du projet pendant la soutenance: "
        "quels actifs ont ete retenus, dans quel cadre de risque, et quelle allocation finale ressort du pipeline.",
    )

    left_col, right_col = st.columns([1.3, 1.0])
    with left_col:
        st.plotly_chart(plot_portfolio_weights(weights), use_container_width=True, config=PLOT_CONFIG)
    with right_col:
        st.markdown(
            f"""
            <div class="insight-panel">
                <div class="insight-title">Scenario selectionne</div>
                <p class="insight-copy">
                    Budget theorique: {_format_currency(budget)}<br>
                    Profil de risque: {risk_profile}<br>
                    Poids maximal par action: {_format_percentage(max_weight, 0)}<br>
                    Strategie retenue: {selected_portfolio_label}<br>
                    Probabilite de gain simulee: {_format_percentage(simulation_summary['probability_of_gain'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if excluded_tickers:
            st.info(
                "Actions exclues de l'optimisation faute d'historique exploitable: "
                + ", ".join(excluded_tickers)
            )
        if use_ai and optimized_with_ai is not None and not optimized_with_ai["success"]:
            st.info("L'optimisation avec IA n'a pas converge. La recommandation actuelle bascule sur la version sans IA.")

    _render_section_header(
        "Methodologie",
        "Le pipeline analytique resume en quatre etapes",
        "Ce decoupage permet d'expliquer simplement la contribution de chaque module sans surcharger la demonstration.",
    )
    _render_process_overview()

with tab_market:
    _render_section_header(
        "Analyse de marche",
        "Lecture des series historiques et des indicateurs de risque/rendement",
        "Les donnees sont chargees depuis les fichiers CSV, nettoyees, puis converties en matrice de prix afin de calculer les rendements, la volatilite et les correlations.",
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Lignes exploitees", _format_integer(len(filtered_market_data)))
    metric_cols[1].metric("Dates de marche", _format_integer(filtered_market_data["Date"].nunique()))
    metric_cols[2].metric("Rendement max", _format_percentage(annualized_returns.max()))
    metric_cols[3].metric("Volatilite moyenne", _format_percentage(annualized_volatility.mean()))

    st.plotly_chart(plot_price_history(price_matrix), use_container_width=True, config=PLOT_CONFIG)
    st.plotly_chart(plot_cumulative_returns(cumulative_returns), use_container_width=True, config=PLOT_CONFIG)
    st.plotly_chart(plot_correlation_matrix(correlation_matrix), use_container_width=True, config=PLOT_CONFIG)

    data_col, stats_col = st.columns(2)
    with data_col:
        st.subheader("Apercu des donnees")
        st.dataframe(filtered_market_data.tail(20), use_container_width=True)
    with stats_col:
        st.subheader("Statistiques descriptives")
        st.dataframe(price_matrix.describe().T.round(2), use_container_width=True)

    summary_metrics = pd.concat(
        [
            _format_metric_table(annualized_returns, "Rendement annualise"),
            _format_metric_table(annualized_volatility, "Volatilite annualisee"),
        ],
        axis=1,
    )
    st.subheader("Synthese par action")
    st.dataframe(
        summary_metrics.style.format(
            {
                "Rendement annualise": "{:.2%}",
                "Volatilite annualisee": "{:.2%}",
            }
        ),
        use_container_width=True,
    )

with tab_ai:
    _render_section_header(
        "Scoring intelligent",
        "Probabilite qu'une action ait un rendement futur positif",
        "Le score IA est estime a partir de variables techniques simples et d'un modele Random Forest. "
        "Il ne remplace pas l'analyse financiere; il apporte un signal additionnel dans le cadre academique du projet.",
    )

    if ai_scores_df is not None:
        metrics = ai_scores_df.attrs.get("evaluation_metrics", {})
        metric_cols = st.columns(5)
        metric_cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0.0):.2%}")
        metric_cols[1].metric("Precision", f"{metrics.get('precision', 0.0):.2%}")
        metric_cols[2].metric("Recall", f"{metrics.get('recall', 0.0):.2%}")
        metric_cols[3].metric("F1 Score", f"{metrics.get('f1_score', 0.0):.2%}")
        metric_cols[4].metric("ROC AUC", f"{metrics.get('roc_auc', 0.0):.2f}" if pd.notna(metrics.get("roc_auc", float("nan"))) else "N/A")

        if not use_ai:
            st.info("Le score IA est bien calcule et affiche ici, mais il n'est pas integre dans l'optimisation finale actuelle.")

        ai_display = ai_scores_df.copy()
        st.plotly_chart(plot_ai_scores(ai_display), use_container_width=True, config=PLOT_CONFIG)

        ai_table_col, ai_insight_col = st.columns([1.1, 0.9])
        with ai_table_col:
            st.dataframe(
                ai_display.style.format({"AI_Score": "{:.2%}"}),
                use_container_width=True,
            )
        with ai_insight_col:
            st.markdown(
                f"""
                <div class="insight-panel">
                    <div class="insight-title">Lecture rapide pour la soutenance</div>
                    <p class="insight-copy">
                        L'action la mieux classee par le modele est <strong>{ai_top_ticker}</strong>
                        avec un score de <strong>{_format_percentage(ai_top_score)}</strong>.
                        Ce score correspond a une probabilite estimee de rendement futur positif
                        sur l'horizon cible du modele.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "Le score IA n'a pas pu etre calcule avec les donnees disponibles."
            + (f" Detail: {ai_error}" if ai_error else "")
        )

with tab_portfolio:
    _render_section_header(
        "Allocation optimale",
        "Portefeuille recommande sous contraintes",
        "Le moteur d'optimisation recherche un compromis entre rendement espere, risque et, si active, contribution du score IA. "
        "Les contraintes de non-negativite, de somme des poids et de poids maximal sont respectees.",
    )

    if not selected_portfolio["success"]:
        st.error(f"L'optimisation n'a pas converge: {selected_portfolio['message']}")
    else:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Rendement attendu", _format_percentage(selected_portfolio["expected_return"]))
        metric_cols[1].metric("Volatilite", _format_percentage(selected_portfolio["volatility"]))
        metric_cols[2].metric("Ratio de Sharpe", f"{selected_portfolio['sharpe_ratio']:.2f}")
        metric_cols[3].metric("Budget alloue", _format_currency(allocation_df["Montant investi (MAD)"].sum()))

        chart_col, table_col = st.columns([1.0, 1.05])
        with chart_col:
            st.plotly_chart(plot_portfolio_weights(weights), use_container_width=True, config=PLOT_CONFIG)
        with table_col:
            st.dataframe(
                allocation_df.style.format(
                    {
                        "Poids": "{:.2%}",
                        "Montant investi (MAD)": "{:,.0f}",
                        "AI_Score": "{:.2%}",
                    }
                ),
                use_container_width=True,
            )

with tab_strategies:
    _render_section_header(
        "Comparaison de strategies",
        "Benchmarker l'apport de l'optimisation et du signal IA",
        "La demonstration compare trois approches: equiponderee, optimisation classique et optimisation enrichie par le score IA lorsque celle-ci est disponible.",
    )

    metric_cols = st.columns(3)
    metric_cols[0].metric("Meilleure valeur finale", best_strategy_by_value)
    metric_cols[1].metric("Meilleur Sharpe", best_strategy_by_sharpe)
    metric_cols[2].metric(
        "Valeur finale max",
        _format_currency(strategy_comparison["Final Portfolio Value"].max()),
    )

    st.dataframe(
        strategy_comparison.style.format(
            {
                "Cumulative Return": "{:.2%}",
                "Annualized Return": "{:.2%}",
                "Annualized Volatility": "{:.2%}",
                "Sharpe Ratio": "{:.2f}",
                "Max Drawdown": "{:.2%}",
                "Final Portfolio Value": "{:,.0f}",
            }
        ),
        use_container_width=True,
    )
    st.plotly_chart(plot_strategy_comparison(strategy_values), use_container_width=True, config=PLOT_CONFIG)

with tab_simulation:
    _render_section_header(
        "Simulation Monte Carlo",
        "Projeter un ensemble de trajectoires possibles",
        "La simulation ne predit pas l'avenir; elle illustre une distribution plausible des trajectoires du portefeuille a partir de son rendement attendu et de sa volatilite historique.",
    )

    metric_cols = st.columns(5)
    metric_cols[0].metric("Scenario pessimiste", _format_currency(simulation_summary["pessimistic_5pct"]))
    metric_cols[1].metric("Scenario median", _format_currency(simulation_summary["median_50pct"]))
    metric_cols[2].metric("Scenario optimiste", _format_currency(simulation_summary["optimistic_95pct"]))
    metric_cols[3].metric("Moyenne finale", _format_currency(simulation_summary["mean_final_value"]))
    metric_cols[4].metric("Probabilite de gain", _format_percentage(simulation_summary["probability_of_gain"]))

    st.plotly_chart(plot_monte_carlo_simulations(simulation_result), use_container_width=True, config=PLOT_CONFIG)

with tab_recommendation:
    _render_section_header(
        "Conclusion",
        "Recommandation finale a presenter",
        "Cette section rassemble le message final de soutenance: allocation recommandee, logique du resultat et rappel des limites academiques.",
    )

    recommendation_text = _build_recommendation_text(
        weights=weights,
        selected_portfolio_label=selected_portfolio_label,
        risk_profile=risk_profile,
        use_ai=use_ai,
    )
    st.markdown(
        f"""
        <div class="insight-panel" style="margin-bottom:1rem;">
            <div class="insight-title">Message de recommandation</div>
            <p class="insight-copy">{recommendation_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    recommendation_table = allocation_df.copy().reset_index()
    recommendation_table.columns = ["Ticker", "Poids", "Montant investi (MAD)"] + recommendation_table.columns.tolist()[3:]
    st.dataframe(
        recommendation_table.style.format(
            {
                "Poids": "{:.2%}",
                "Montant investi (MAD)": "{:,.0f}",
                "AI_Score": "{:.2%}",
            }
        ),
        use_container_width=True,
    )
