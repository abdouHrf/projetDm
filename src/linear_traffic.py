"""
Régression Linéaire — corrélation volume automobile ↔ concentrations PM2.5 / NO2.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    data = df.dropna(subset=["pm25", "no2", "traffic_volume"]).copy()
    data["is_weekend"] = (data["date"].dt.weekday >= 5).astype(int)
    data["month"] = data["date"].dt.month

    feature_cols = ["traffic_volume", "is_weekend", "month"]
    for col in ["temperature", "humidity", "wind_speed"]:
        if col in data.columns and data[col].notna().mean() > 0.5:
            data[col] = data[col].fillna(data[col].median())
            feature_cols.append(col)

    X = data[feature_cols]
    y_pm25 = data["pm25"]
    y_no2 = data["no2"]
    return X, y_pm25, y_no2


def train_linear_models(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y_pm25, y_no2 = prepare_features(df)
    X_train, X_test, ypm_train, ypm_test = train_test_split(
        X, y_pm25, test_size=test_size, random_state=seed
    )
    _, _, yno_train, yno_test = train_test_split(
        X, y_no2, test_size=test_size, random_state=seed
    )

    model_pm = LinearRegression().fit(X_train, ypm_train)
    model_no2 = LinearRegression().fit(X_train, yno_train)

    pred_pm = model_pm.predict(X_test)
    pred_no2 = model_no2.predict(X_test)

    metrics = {
        "pm25": {
            "r2": r2_score(ypm_test, pred_pm),
            "mae": mean_absolute_error(ypm_test, pred_pm),
            "rmse": float(np.sqrt(mean_squared_error(ypm_test, pred_pm))),
            "coef_traffic": float(model_pm.coef_[0]),
        },
        "no2": {
            "r2": r2_score(yno_test, pred_no2),
            "mae": mean_absolute_error(yno_test, pred_no2),
            "rmse": float(np.sqrt(mean_squared_error(yno_test, pred_no2))),
            "coef_traffic": float(model_no2.coef_[0]),
        },
        "features": list(X.columns),
    }

    joblib.dump(model_pm, MODELS_DIR / "linear_pm25.joblib")
    joblib.dump(model_no2, MODELS_DIR / "linear_no2.joblib")

    # Visualisations
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.regplot(
        x=df["traffic_volume"],
        y=df["pm25"],
        ax=axes[0],
        scatter_kws={"alpha": 0.25, "s": 12},
        line_kws={"color": "crimson"},
    )
    axes[0].set_title("PM2.5 vs volume automobile")
    axes[0].set_xlabel("Volume de trafic")
    axes[0].set_ylabel("PM2.5 (µg/m³)")

    sns.regplot(
        x=df["traffic_volume"],
        y=df["no2"],
        ax=axes[1],
        scatter_kws={"alpha": 0.25, "s": 12},
        line_kws={"color": "darkorange"},
    )
    axes[1].set_title("NO2 vs volume automobile")
    axes[1].set_xlabel("Volume de trafic")
    axes[1].set_ylabel("NO2 (µg/m³)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "linear_traffic_correlation.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(ypm_test, pred_pm, alpha=0.35, s=18)
    lims = [min(ypm_test.min(), pred_pm.min()), max(ypm_test.max(), pred_pm.max())]
    ax.plot(lims, lims, "r--", label="idéal")
    ax.set_xlabel("PM2.5 réel")
    ax.set_ylabel("PM2.5 prédit")
    ax.set_title(f"Régression linéaire PM2.5 — R²={metrics['pm25']['r2']:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "linear_pm25_pred_vs_real.png", dpi=140)
    plt.close(fig)

    return {
        "model_pm25": model_pm,
        "model_no2": model_no2,
        "metrics": metrics,
        "X_test": X_test,
        "y_pm25_test": ypm_test,
        "pred_pm25": pred_pm,
    }


def print_report(result: dict) -> None:
    m = result["metrics"]
    print("=== Régression Linéaire (trafic → pollution) ===")
    print(f"Features: {m['features']}")
    for target in ("pm25", "no2"):
        print(
            f"  {target.upper()}: R²={m[target]['r2']:.3f} | "
            f"MAE={m[target]['mae']:.2f} | RMSE={m[target]['rmse']:.2f} | "
            f"coef(trafic)={m[target]['coef_traffic']:.5f}"
        )
