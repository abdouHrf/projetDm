"""
Chargement / génération des données air + trafic urbain.

Sources cibles (Kaggle) :
  - Air Quality Data in India (city_day / city_hour)
  - Urban Traffic Density
  - Optionnel : mesures type US EPA (PM2.5, NO2)

Si aucun CSV n'est présent dans data/raw/, un jeu réaliste est généré
pour permettre d'exécuter tout le pipeline hors connexion Kaggle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad"]

# Seuils indicatifs (µg/m³) — OMS / CPCB (simplifiés)
PM25_ALERT = 60.0
NO2_ALERT = 80.0


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_dataset(
    n_days: int = 730,
    seed: int = 42,
    start: str = "2022-01-01",
) -> pd.DataFrame:
    """Génère une série journalière air + trafic pour plusieurs villes indiennes."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=n_days, freq="D")
    rows = []

    city_base = {
        "Delhi": {"pm25": 95, "no2": 55, "traffic": 18000, "season_amp": 45},
        "Mumbai": {"pm25": 55, "no2": 40, "traffic": 15000, "season_amp": 25},
        "Bengaluru": {"pm25": 40, "no2": 32, "traffic": 12000, "season_amp": 18},
        "Chennai": {"pm25": 45, "no2": 35, "traffic": 11000, "season_amp": 20},
        "Kolkata": {"pm25": 70, "no2": 48, "traffic": 13000, "season_amp": 30},
        "Hyderabad": {"pm25": 50, "no2": 38, "traffic": 12500, "season_amp": 22},
    }

    for city in CITIES:
        base = city_base[city]
        for i, dt in enumerate(dates):
            # Saisonnalité hivernale (pics Dec–Feb) + weekend
            day_of_year = dt.dayofyear
            winter = np.cos(2 * np.pi * (day_of_year - 15) / 365)
            weekend = 1.0 if dt.weekday() >= 5 else 0.0

            traffic = (
                base["traffic"]
                * (1 - 0.22 * weekend)
                * (1 + 0.08 * np.sin(2 * np.pi * i / 7))
                + rng.normal(0, 800)
            )
            traffic = max(2000, traffic)

            # Pollution liée au trafic + météo (proxy) + bruit
            temp = 28 - 10 * winter + rng.normal(0, 2)
            humidity = 55 + 15 * winter + rng.normal(0, 5)
            wind = max(0.5, 3.5 - 1.2 * winter + rng.normal(0, 0.6))

            traffic_effect = 0.0022 * traffic
            pm25 = (
                base["pm25"]
                + base["season_amp"] * winter
                + traffic_effect
                - 3.5 * wind
                + 0.15 * humidity
                + rng.normal(0, 8)
            )
            no2 = (
                base["no2"]
                + 0.55 * base["season_amp"] * winter
                + 0.0015 * traffic
                - 2.0 * wind
                + rng.normal(0, 5)
            )

            pm25 = float(np.clip(pm25, 5, 350))
            no2 = float(np.clip(no2, 5, 200))

            rows.append(
                {
                    "date": dt,
                    "city": city,
                    "pm25": round(pm25, 2),
                    "no2": round(no2, 2),
                    "traffic_volume": int(traffic),
                    "temperature": round(float(temp), 2),
                    "humidity": round(float(np.clip(humidity, 10, 100)), 2),
                    "wind_speed": round(float(wind), 2),
                }
            )

    return pd.DataFrame(rows)


def _load_kaggle_csvs() -> pd.DataFrame | None:
    """Fusionne city_day + trafic si les fichiers Kaggle sont dans data/raw/."""
    air_candidates = [
        RAW_DIR / "city_day.csv",
        RAW_DIR / "air_quality_india.csv",
        RAW_DIR / "AirQuality.csv",
    ]
    traffic_candidates = [
        RAW_DIR / "urban_traffic_density.csv",
        RAW_DIR / "traffic.csv",
        RAW_DIR / "Traffic.csv",
    ]

    air_path = next((p for p in air_candidates if p.exists()), None)
    if air_path is None:
        return None

    air = pd.read_csv(air_path)
    air.columns = [c.strip().lower().replace(" ", "_") for c in air.columns]

    # Normalisation colonnes courantes (dataset Inde)
    rename = {
        "pm2.5": "pm25",
        "pm2_5": "pm25",
        "pm25": "pm25",
        "no2": "no2",
        "city": "city",
        "date": "date",
        "datetime": "date",
    }
    air = air.rename(columns={c: rename[c] for c in air.columns if c in rename})

    if "date" not in air.columns or "pm25" not in air.columns:
        return None

    air["date"] = pd.to_datetime(air["date"], errors="coerce")
    air = air.dropna(subset=["date", "pm25"])

    keep = [c for c in ["date", "city", "pm25", "no2"] if c in air.columns]
    air = air[keep].copy()

    traffic_path = next((p for p in traffic_candidates if p.exists()), None)
    if traffic_path is not None:
        traffic = pd.read_csv(traffic_path)
        traffic.columns = [c.strip().lower().replace(" ", "_") for c in traffic.columns]
        # Tentative de jointure souple
        t_date = next((c for c in traffic.columns if "date" in c or "time" in c), None)
        t_vol = next(
            (c for c in traffic.columns if "traffic" in c or "volume" in c or "count" in c),
            None,
        )
        if t_date and t_vol:
            traffic[t_date] = pd.to_datetime(traffic[t_date], errors="coerce")
            traffic = traffic.rename(columns={t_date: "date", t_vol: "traffic_volume"})
            if "city" in traffic.columns and "city" in air.columns:
                air = air.merge(
                    traffic[["date", "city", "traffic_volume"]],
                    on=["date", "city"],
                    how="left",
                )
            else:
                daily = (
                    traffic.groupby(traffic["date"].dt.date)["traffic_volume"]
                    .mean()
                    .reset_index()
                )
                daily["date"] = pd.to_datetime(daily["date"])
                air["date_only"] = air["date"].dt.normalize()
                air = air.merge(daily, left_on="date_only", right_on="date", how="left", suffixes=("", "_t"))
                air = air.drop(columns=["date_only", "date_t"], errors="ignore")

    if "traffic_volume" not in air.columns:
        # Proxy trafic à partir de NO2 / jour de semaine si fichier trafic absent
        rng = np.random.default_rng(0)
        air["traffic_volume"] = (
            8000
            + 80 * air.get("no2", pd.Series(40, index=air.index)).fillna(40)
            - 1500 * air["date"].dt.weekday.ge(5).astype(int)
            + rng.normal(0, 500, len(air))
        ).clip(2000, 40000).astype(int)

    if "no2" not in air.columns:
        air["no2"] = (0.45 * air["pm25"] + 15).clip(5, 200)

    if "city" not in air.columns:
        air["city"] = "Unknown"

    if "temperature" not in air.columns:
        air["temperature"] = np.nan
    if "humidity" not in air.columns:
        air["humidity"] = np.nan
    if "wind_speed" not in air.columns:
        air["wind_speed"] = np.nan

    return air


def load_dataset(force_synthetic: bool = False) -> tuple[pd.DataFrame, str]:
    """
    Charge les données réelles si disponibles, sinon génère un dataset synthétique.
    Retourne (dataframe, source).
    """
    ensure_dirs()

    if not force_synthetic:
        real = _load_kaggle_csvs()
        if real is not None and len(real) > 100:
            real = real.sort_values(["city", "date"]).reset_index(drop=True)
            out = PROCESSED_DIR / "air_traffic_merged.csv"
            real.to_csv(out, index=False)
            return real, f"kaggle:{out.name}"

    df = generate_synthetic_dataset()
    out = PROCESSED_DIR / "air_traffic_merged.csv"
    df.to_csv(out, index=False)
    # Copie aussi en raw pour traçabilité
    df.to_csv(RAW_DIR / "synthetic_air_traffic.csv", index=False)
    return df, "synthetic"


def add_alert_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Alerte sanitaire = 1 si PM2.5 ou NO2 dépasse les seuils."""
    out = df.copy()
    out["alert"] = (
        (out["pm25"] >= PM25_ALERT) | (out["no2"] >= NO2_ALERT)
    ).astype(int)
    out["aqi_proxy"] = (out["pm25"] * 0.7 + out["no2"] * 0.3).round(2)
    return out


def restriction_measure(pm25_pred: float, alert_proba: float) -> str:
    """Recommande une mesure de restriction selon le risque prédit."""
    if pm25_pred >= 150 or alert_proba >= 0.85:
        return "Restriction forte : circulation alternée + limitation industrielle"
    if pm25_pred >= 90 or alert_proba >= 0.6:
        return "Restriction modérée : réduction trafic heures de pointe"
    if pm25_pred >= PM25_ALERT or alert_proba >= 0.4:
        return "Vigilance : conseils sanitaires + transports publics renforcés"
    return "Situation normale : surveillance continue"


if __name__ == "__main__":
    data, source = load_dataset()
    data = add_alert_labels(data)
    print(f"Source: {source}")
    print(data.head())
    print(data.shape)
    print(data["alert"].value_counts())
