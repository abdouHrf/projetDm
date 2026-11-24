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