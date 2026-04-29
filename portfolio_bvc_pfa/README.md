# Optimisation intelligente d'un portefeuille d'investissement sous contraintes

## Objectif

Ce projet propose un MVP academique en Python pour analyser des actions cotees a la Bourse de Casablanca, produire un score IA d'attractivite, optimiser un portefeuille sous contraintes, comparer plusieurs strategies et simuler l'evolution d'un portefeuille via une application Streamlit.

Cette application est developpee dans un cadre academique. Elle ne constitue pas un conseil financier professionnel. Les resultats sont bases sur des donnees historiques et ne garantissent pas les performances futures.

## Structure du projet

```text
portfolio_bvc_pfa/
|-- data/
|   |-- raw/
|   |-- processed/
|-- notebooks/
|   |-- 01_data_preparation.ipynb
|   |-- 02_financial_indicators.ipynb
|   |-- 03_ai_scoring.ipynb
|   |-- 04_portfolio_optimization.ipynb
|   |-- 05_simulation_backtesting.ipynb
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_loader.py
|   |-- indicators.py
|   |-- features.py
|   |-- ai_model.py
|   |-- optimizer.py
|   |-- simulator.py
|   |-- backtester.py
|   |-- plots.py
|   |-- utils.py
|-- app/
|   |-- streamlit_app.py
|-- reports/
|   |-- figures/
|-- tests/
|   |-- test_indicators.py
|   |-- test_optimizer.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Technologies utilisees

- Python 3.10+
- pandas
- numpy
- scikit-learn
- scipy
- matplotlib
- plotly
- streamlit

## Installation

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Lancement de l'application

```bash
streamlit run app/streamlit_app.py
```

## Format attendu des donnees

Le systeme charge des fichiers CSV depuis `data/raw/` ou `data/processed/`.

Colonnes minimales obligatoires :

- `Date`
- `Ticker`
- `Close`

Colonnes optionnelles :

- `Open`
- `High`
- `Low`
- `Volume`

Exemple :

```csv
Date,Ticker,Open,High,Low,Close,Volume
2022-01-03,ATW,430,435,428,432,15000
2022-01-04,ATW,432,438,431,436,18000
```

Un jeu de donnees fictif est fourni dans `data/raw/sample_market_data.csv` pour demontrer le pipeline avec 5 actions et plus de 300 dates.

## Fonctionnalites principales

1. Chargement et nettoyage de donnees de marche.
2. Calcul des rendements et indicateurs financiers.
3. Construction de features techniques.
4. Scoring IA via `RandomForestClassifier`.
5. Optimisation sous contraintes de poids et de risque.
6. Comparaison entre portefeuille equipondere, optimise sans IA et optimise avec IA.
7. Simulation Monte Carlo.
8. Visualisation dans une interface Streamlit.

## Limites du projet

- Le projet est concu comme un MVP academique et non comme un systeme de trading en production.
- Les scores IA s'appuient sur des variables techniques simples et sur des donnees historiques.
- Les performances historiques ne garantissent pas les resultats futurs.
- Le module IA peut devenir moins pertinent si l'historique disponible est trop court ou incomplet.
- Les donnees fictives servent uniquement a valider le fonctionnement de bout en bout.

