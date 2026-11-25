
"""
Chargement des données réelles :
  - data/raw/city_day.csv          (Air Quality Data in India, CPCB)
  - data/raw/urban_traffic.csv     (Urban / Futuristic City Traffic Density, Kaggle)

Le fichier trafic n'a pas de dates civiles : on agrège la densité par jour de
semaine, puis on la joint aux mesures journalières d'air (Date → weekday).
"""

from future import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(file).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PM25_ALERT = 60.0
NO2_ALERT = 80.0

WEEKDAY_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

TRAFFIC_CANDIDATES = [
    RAW_DIR / "urban_traffic.csv",
    RAW_DIR / "futuristic_city_traffic.csv",
    RAW_DIR / "urban_traffic_density.csv",
]


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_urban_traffic_copy() -> Path:
    """Garantit la présence de urban_traffic.csv (copie du fichier Kaggle déjà téléchargé)."""
    target = RAW_DIR / "urban_traffic.csv"
    if target.exists() and target.stat().st_size > 1000:
        return target
    source = next((p for p in TRAFFIC_CANDIDATES if p.exists() and p.name != "urban_traffic.csv"), None)
    if source is None:
        raise FileNotFoundError(
            "Fichier trafic introuvable. Placez urban_traffic.csv (ou futuristic_city_traffic.csv) dans data/raw/."
        )
    shutil.copyfile(source, target)
    return target


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_").replace(".", "_") for c in out.columns]
    return out


def load_air_quality() -> pd.DataFrame:
    air_path = RAW_DIR / "city_day.csv"
    if not air_path.exists():
        raise FileNotFoundError("data/raw/city_day.csv est manquant.")

    air = _normalize_columns(pd.read_csv(air_path))
    rename = {
        "pm2_5": "pm25",
        "pm25": "pm25",
        "no2": "no2",
        "city": "city",
        "date": "date",
        "aqi": "aqi",
    }
    air = air.rename(columns={c: rename[c] for c in air.columns if c in rename})
    air["date"] = pd.to_datetime(air["date"], errors="coerce")
    air = air.dropna(subset=["date", "city"])

    keep = [c for c in ["date", "city", "pm25", "no2", "pm10", "co", "so2", "o3", "aqi"] if c in air.columns]
    air = air[keep].copy()
    for col in ["pm25", "no2"]:
        if col not in air.columns:
            raise ValueError(f"Colonne {col} absente de city_day.csv")
        air[col] = pd.to_numeric(air[col], errors="coerce")

    air = air.sort_values(["city", "date"])
    # Interpolation temporelle par ville (trous CPCB fréquents)
    air[["pm25", "no2"]] = air.groupby("city")[["pm25", "no2"]].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    air = air.dropna(subset=["pm25", "no2"])
    return air.reset_index(drop=True)


def load_traffic() -> pd.DataFrame:
    path = _ensure_urban_traffic_copy()
    usecols = None
    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)
    wanted = []
    for c in cols:
        cl = c.lower()
        if cl in {"city", "day of week", "hour of day", "traffic density", "weather", "speed", "is peak hour"}:
            wanted.append(c)
    usecols = wanted or None
    traffic = _normalize_columns(pd.read_csv(path, usecols=usecols))

    dens_col = next((c for c in traffic.columns if "density" in c or "traffic" in c), None)
    if dens_col is None:
        raise ValueError("Aucune colonne de densité/trafic dans urban_traffic.csv")
    traffic = traffic.rename(columns={dens_col: "traffic_density"})
    traffic["traffic_density"] = pd.to_numeric(traffic["traffic_density"], errors="coerce")
    if "day_of_week" not in traffic.columns:
        raise ValueError("Colonne Day Of Week absente du fichier trafic.")
    traffic["weekday"] = traffic["day_of_week"].astype(str).str.strip().str.lower().map(WEEKDAY_MAP)
    traffic = traffic.dropna(subset=["weekday", "traffic_density"])
    traffic["weekday"] = traffic["weekday"].astype(int)
    return traffic


def merge_air_and_traffic(air: pd.DataFrame, traffic: pd.DataFrame) -> pd.DataFrame:
    """Jointure réelle : Date air → weekday ↔️ densité moyenne du jour dans le dataset trafic."""
    agg_kwargs = {"traffic_density": ("traffic_density", "mean")}
    if "speed" in traffic.columns:
        agg_kwargs["traffic_speed"] = ("speed", "mean")
    by_weekday = traffic.groupby("weekday").agg(**agg_kwargs).reset_index()

    out = air.copy()
    out["weekday"] = out["date"].dt.weekday
    out = out.merge(by_weekday, on="weekday", how="left")
    # Volume utilisé par les modèles : densité * 10_000 (échelle lisible, source réelle)
    out["traffic_volume"] = (out["traffic_density"] * 10000).round(2)
    return out


def generate_synthetic_dataset(*_args, **_kwargs) -> pd.DataFrame:
    raise RuntimeError(
        "Le mode synthétique est désactivé. Utilisez city_day.csv + urban_traffic.csv."
    )


def load_dataset(force_synthetic: bool = False) -> tuple[pd.DataFrame, str]:
    ensure_dirs()
    if force_synthetic:
        raise RuntimeError("force_synthetic n'est plus supporté : le projet utilise les CSV réels.")

    air = load_air_quality()
    traffic = load_traffic()
    merged = merge_air_and_traffic(air, traffic)
    merged = merged.sort_values(["city", "date"]).reset_index(drop=True)

    out = PROCESSED_DIR / "air_traffic_merged.csv"
    merged.to_csv(out, index=False)
    return merged, f"city_day.csv + urban_traffic.csv ({out.name})"


def add_alert_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["alert"] = ((out["pm25"] >= PM25_ALERT) | (out["no2"] >= NO2_ALERT)).astype(int)
    out["aqi_proxy"] = (out["pm25"] * 0.7 + out["no2"] * 0.3).round(2)
    return out


def restriction_measure(pm25_pred: float, alert_proba: float) -> str:
    if pm25_pred >= 150 or alert_proba >= 0.85:
        return "Restriction forte : circulation alternée + limitation industrielle"
    if pm25_pred >= 90 or alert_proba >= 0.6:
        return "Restriction modérée : réduction trafic heures de pointe"
    if pm25_pred >= PM25_ALERT or alert_proba >= 0.4:
        return "Vigilance : conseils sanitaires + transports publics renforcés"
    return "Situation normale : surveillance continue"


if name == "main":
    data, source = load_dataset()
    data = add_alert_labels(data)
    print(f"Source: {source}")
    print(data.head())
    print(data.shape)
    print(data["alert"].value_counts())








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

from future import annotations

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

ROOT = Path(file).resolve().parent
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
    df["date"] = import("pandas").to_datetime(df["date"])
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


if name == "main":
    main()