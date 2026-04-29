from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRADING_DAYS = 252
DEFAULT_MAX_WEIGHT = 0.25
DEFAULT_RISK_PROFILE = "Equilibre"
DEFAULT_USE_AI = True
DEFAULT_AI_SCORE_WEIGHT = 0.15
DEFAULT_SIMULATION_HORIZON = 252
DEFAULT_N_SIMULATIONS = 1000
DEFAULT_INITIAL_VALUE = 10000.0
DEFAULT_TARGET_HORIZON = 20

RISK_PROFILES = {
    "Prudent": 10.0,
    "Equilibre": 5.0,
    "Dynamique": 2.0,
}

ACADEMIC_DISCLAIMER = (
    "Cette application est developpee dans un cadre academique. "
    "Elle ne constitue pas un conseil financier professionnel. "
    "Les resultats sont bases sur des donnees historiques et ne "
    "garantissent pas les performances futures."
)

