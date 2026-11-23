
"""
Régression Logistique — émission d'alertes sanitaires (pic de pollution).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"


def prepare_alert_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    required_cols = [
        "date",
        "city",
        "pm25",
        "no2",
        "traffic_volume",
        "alert",
    ]

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes : {missing_cols}")

    data = df.copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    numeric_cols = [
        "pm25",
        "no2",
        "traffic_volume",
        "alert",
        "temperature",
        "humidity",
        "wind_speed",
    ]

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(
        subset=["date", "city", "pm25", "no2", "traffic_volume", "alert"]
    ).copy()

    if data.empty:
        raise ValueError("Aucune donnée valide après le nettoyage.")

    data = data.sort_values(["city", "date"]).copy()

    data["is_weekend"] = (data["date"].dt.weekday >= 5).astype(int)
    data["month"] = data["date"].dt.month

    data["pm25_lag1"] = data.groupby("city")["pm25"].shift(1)
    data["no2_lag1"] = data.groupby("city")["no2"].shift(1)

    data = data.dropna(subset=["pm25_lag1", "no2_lag1"]).copy()

    # Pour l'alerte J+0, on n'utilise PAS pm25/no2 du jour
    # afin d'éviter la fuite de données (data leakage).
    feature_cols = [
        "traffic_volume",
        "is_weekend",
        "month",
        "pm25_lag1",
        "no2_lag1",
    ]

    for col in ["temperature", "humidity", "wind_speed"]:
        if col in data.columns and data[col].notna().mean() > 0.5:
            median_value = data[col].median()
            data[col] = data[col].fillna(median_value)
            feature_cols.append(col)

    X = data[feature_cols]
    y = data["alert"].astype(int)

    return X, y


def train_logistic_alert(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:

    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y = prepare_alert_features(df)

    if len(X) < 10:
        raise ValueError(
            f"Données insuffisantes pour entraîner le modèle : {len(X)} lignes."
        )

    if y.nunique() < 2:
        raise ValueError(
            "La variable alert doit contenir les deux classes 0 et 1."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Chaque classe doit contenir au moins deux observations."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler()

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )

    model.fit(X_train_s, y_train)

    proba = model.predict_proba(X_test_s)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "features": list(X.columns),
        "report": classification_report(
            y_test,
            pred,
            digits=3,
            zero_division=0,
        ),
    }

    joblib.dump(model, MODELS_DIR / "logistic_alert.joblib")
    joblib.dump(scaler, MODELS_DIR / "logistic_scaler.joblib")
    joblib.dump(list(X.columns), MODELS_DIR / "logistic_features.joblib")

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(5, 4))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        pred,
        ax=ax,
        cmap="Blues",
    )

    ax.set_title("Alertes sanitaires — matrice de confusion")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "logistic_confusion.png", dpi=140)
    plt.close(fig)

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, proba)

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {metrics['roc_auc']:.3f}",
    )

    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbe ROC — alerte sanitaire")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "logistic_roc.png", dpi=140)
    plt.close(fig)

    # Importance des variables (coefficients)
    coef = pd.Series(
        model.coef_[0],
        index=X.columns,
    ).sort_values()

    fig, ax = plt.subplots(figsize=(7, 4))

    coef.plot(
        kind="barh",
        ax=ax,
        color=np.where(coef >= 0, "crimson", "steelblue"),
    )

    ax.set_title("Coefficients de la régression logistique")
    ax.set_xlabel("Poids")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "logistic_coefficients.png", dpi=140)
    plt.close(fig)

    return {
        "model": model,
        "scaler": scaler,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "proba": proba,
        "pred": pred,
    }


def print_report(result: dict) -> None:
    m = result["metrics"]

    print("=== Régression Logistique (alertes sanitaires) ===")
    print(
        f"Accuracy={m['accuracy']:.3f} | "
        f"F1={m['f1']:.3f} | "
        f"ROC-AUC={m['roc_auc']:.3f}"
    )
    print(m["report"])
