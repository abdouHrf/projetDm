"""
Projet 12 ÔÇö Surveillance Environnementale & Qualit├® de l'Air

Pipeline :
  1. Chargement / g├®n├®ration des donn├®es (Inde / EPA-like + trafic urbain)
  2. EDA rapide
  3. R├®gression lin├®aire (trafic ÔåÆ PM2.5 / NO2)
  4. R├®gression logistique (alertes sanitaires)
  5. LSTM (pr├®vision temporelle)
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
    ax.set_title("Corr├®lations pollution / trafic / m├®t├®o")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Projet 12 ÔÇö Qualit├® de l'air")
    parser.add_argument("--city", default="Delhi", help="Ville pour le LSTM")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs LSTM")
    args = parser.parse_args()

    print("Projet 12 : Surveillance Environnementale & Qualit├® de l'Air")
    df, source = load_dataset()
    df["date"] = __import__("pandas").to_datetime(df["date"])
    df = add_alert_labels(df)
    print(f"Donn├®es: {df.shape[0]} lignes | source={source}")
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

    print("\nFigures ÔåÆ reports/figures/")
    print("Mod├¿les ÔåÆ models/")
    print("Plan ÔåÆ reports/plan_restriction.csv")


if __name__ == "__main__":
    main()
