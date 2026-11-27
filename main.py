"""
Projet 12 — Surveillance Environnementale & Qualité de l'Air

Pipeline :
  1. Chargement / génération des données (Inde / EPA-like + trafic urbain)
  2. EDA rapide
  3. Régression linéaire (trafic → PM2.5 / NO2)
  4. Régression logistique (alertes sanitaires)
  5. LSTM (prévision temporelle)
  6. Coordination des mesures de restriction
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import add_alert_labels, load_dataset
from src.decision_support import build_restriction_plan, print_plan
from src.linear_traffic import print_report as print_linear
from src.linear_traffic import train_linear_models
from src.logistic_alert import print_report as print_logistic
from src.logistic_alert import train_logistic_alert
from src.lstm_forecast import print_report as print_lstm
from src.lstm_forecast import train_lstm

ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "reports" / "figures"


def run_eda(df) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== EDA ===")
    print(df.select_dtypes(include="number").describe().round(2))
    print("\nAlertes:", df["alert"].value_counts().to_dict())

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="city", y="pm25", ax=ax, color="#4a6fa5")
    ax.axhline(60, color="crimson", linestyle="--", label="seuil alerte PM2.5")
    ax.set_title("Distribution PM2.5 par ville")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_pm25_by_city.png", dpi=140)
    plt.close(fig)

    corr_cols = [c for c in ["pm25", "no2", "traffic_volume", "traffic_density", "aqi"] if c in df.columns]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="RdYlBu_r", center=0, ax=ax, fmt=".2f")
    ax.set_title("Corrélations pollution / trafic / météo")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Projet 12 — Qualité de l'air")
    parser.add_argument("--city", default="Delhi", help="Ville pour le LSTM")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs LSTM")
    args = parser.parse_args()

    print("Projet 12 : Surveillance Environnementale & Qualité de l'Air")
    df, source = load_dataset()
    df["date"] = __import__("pandas").to_datetime(df["date"])
    df = add_alert_labels(df)
    print(f"Données: {df.shape[0]} lignes | source={source}")
    print("Villes:", ", ".join(sorted(df["city"].dropna().unique().astype(str))))

    run_eda(df)

    linear = train_linear_models(df)
    print_linear(linear)

    logistic = train_logistic_alert(df)
    print_logistic(logistic)

    lstm = train_lstm(df, city=args.city, epochs=args.epochs, verbose=1)
    print_lstm(lstm)

    plan = build_restriction_plan(df, lstm, logistic)
    print_plan(plan)

    print("\nFigures → reports/figures/")
    print("Modèles → models/")
    print("Plan → reports/plan_restriction.csv")


if __name__ == "__main__":
    main()
