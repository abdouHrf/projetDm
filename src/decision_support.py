"""
Coordination des mesures de restriction à partir des sorties des modèles.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .data_loader import PM25_ALERT, restriction_measure

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"


def build_restriction_plan(
    df: pd.DataFrame,
    lstm_result: dict,
    logistic_result: dict | None = None,
) -> pd.DataFrame:
    """Construit un plan simple ville / risque / mesure recommandée."""
    city = lstm_result["city"]
    next_pred = lstm_result["next_day_prediction"]
    pm25_pred = next_pred.get("pm25", float("nan"))

    # Probabilité d'alerte : moyenne des proba test (proxy) ou seuil LSTM
    if logistic_result is not None:
        alert_proba = float(logistic_result["proba"].mean())
        # Affinage local : si prévision PM2.5 élevée, on augmente le risque
        alert_proba = min(1.0, 0.6 * alert_proba + 0.4 * min(1.0, pm25_pred / 150))
    else:
        alert_proba = min(1.0, pm25_pred / 150)

    measure = restriction_measure(pm25_pred, alert_proba)

    plan = pd.DataFrame(
        [
            {
                "city": city,
                "pm25_pred_j1": round(pm25_pred, 2),
                "no2_pred_j1": round(next_pred.get("no2", float("nan")), 2),
                "alert_proba": round(alert_proba, 3),
                "seuil_pm25": PM25_ALERT,
                "mesure_recommandee": measure,
            }
        ]
    )

    # Historique récent d'alertes par ville
    recent = (
        df.sort_values("date")
        .groupby("city")
        .tail(30)
        .groupby("city")
        .agg(
            jours_alerte=("alert", "sum"),
            pm25_moyen=("pm25", "mean"),
            trafic_moyen=("traffic_volume", "mean"),
        )
        .reset_index()
        .sort_values("jours_alerte", ascending=False)
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(recent["city"], recent["jours_alerte"], color="#8b2942")
    ax.set_title("Jours d'alerte (30 derniers jours) par ville")
    ax.set_ylabel("Nombre de jours")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "restriction_alert_days.png", dpi=140)
    plt.close(fig)

    plan.to_csv(REPORTS_DIR / "plan_restriction.csv", index=False)
    recent.to_csv(REPORTS_DIR / "alerte_30j_par_ville.csv", index=False)
    return plan


def print_plan(plan: pd.DataFrame) -> None:
    print("=== Coordination des mesures de restriction ===")
    for _, row in plan.iterrows():
        print(
            f"  {row['city']}: PM2.5 prévu={row['pm25_pred_j1']} µg/m³ | "
            f"P(alerte)={row['alert_proba']} → {row['mesure_recommandee']}"
        )
