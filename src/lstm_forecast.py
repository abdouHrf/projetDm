
"""
LSTM multi-villes — prévision PM2.5 / NO2.
Un seul modèle apprend sur toutes les villes.
Les séquences restent séparées par ville.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"


def build_lstm(lookback: int, n_features: int):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

    model = Sequential([
        Input(shape=(lookback, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(2),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_lstm_all_cities(
    df: pd.DataFrame,
    lookback: int = 14,
    epochs: int = 20,
    batch_size: int = 32,
    verbose: int = 0,
) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["city"] = work["city"].astype(str)

    cities = sorted(work["city"].dropna().unique().tolist())
    city_to_id = {name: i for i, name in enumerate(cities)}
    n_cities = len(cities)

    # Préparation des séquences séparément pour chaque ville.
    train_sequences, train_targets = [], []
    test_sequences, test_targets = [], []
    test_dates = {}

    for city in cities:
        city_df = (
            work[work["city"] == city]
            .sort_values("date")
            .dropna(subset=["pm25", "no2"])
            .reset_index(drop=True)
        )

        values = city_df[["pm25", "no2"]].to_numpy(dtype="float32")

        if len(values) < lookback + 10:
            continue

        split = int(len(values) * 0.8)
        city_id = np.eye(n_cities, dtype="float32")[city_to_id[city]]

        # Entraînement : les cibles restent avant le point de séparation.
        for i in range(lookback, split):
            train_sequences.append((values[i-lookback:i], city_id))
            train_targets.append(values[i])

        # Test : les séquences utilisent uniquement le passé disponible.
        for i in range(max(lookback, split), len(values)):
            test_sequences.append((values[i-lookback:i], city_id))
            test_targets.append(values[i])

        test_dates[city] = city_df["date"].iloc[
            max(lookback, split):
        ].reset_index(drop=True)

    if not train_sequences or not test_sequences:
        raise ValueError("Pas assez de données pour entraîner le modèle multi-villes.")

    # Le scaler est ajusté uniquement sur les données d'entraînement.
    scaler = MinMaxScaler()
    scaler.fit(np.asarray(train_targets, dtype="float32"))

    def make_inputs(samples):
        result = []
        for sequence, city_id in samples:
            scaled_sequence = scaler.transform(sequence)
            city_features = np.repeat(
                city_id.reshape(1, -1), lookback, axis=0
            )
            result.append(np.concatenate(
                [scaled_sequence, city_features], axis=1
            ))
        return np.asarray(result, dtype="float32")

    X_train = make_inputs(train_sequences)
    X_test = make_inputs(test_sequences)

    y_train = scaler.transform(
        np.asarray(train_targets, dtype="float32")
    )
    y_test = scaler.transform(
        np.asarray(test_targets, dtype="float32")
    )

    model = build_lstm(lookback, 2 + n_cities)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )

    pred_scaled = model.predict(X_test, verbose=0)
    y_true_all = scaler.inverse_transform(y_test)
    y_pred_all = scaler.inverse_transform(pred_scaled)

    # Reconstituer les résultats de chaque ville.
    results = {}
    offset = 0

    for city in cities:
        city_df = (
            work[work["city"] == city]
            .sort_values("date")
            .dropna(subset=["pm25", "no2"])
            .reset_index(drop=True)
        )

        if city not in test_dates:
            continue

        split = int(len(city_df) * 0.8)
        count = len(city_df) - max(lookback, split)

        if count <= 0:
            continue

        city_true = y_true_all[offset:offset + count]
        city_pred = y_pred_all[offset:offset + count]
        offset += count

        metrics = {}
        for j, name in enumerate(("pm25", "no2")):
            metrics[name] = {
                "r2": float(r2_score(city_true[:, j], city_pred[:, j])),
                "mae": float(mean_absolute_error(city_true[:, j], city_pred[:, j])),
                "rmse": float(np.sqrt(
                    mean_squared_error(city_true[:, j], city_pred[:, j])
                )),
            }

        # Prévision du jour suivant à partir des dernières observations.
        last_values = city_df[["pm25", "no2"]].tail(lookback).to_numpy(
            dtype="float32"
        )
        scaled_last = scaler.transform(last_values)
        city_id = np.eye(n_cities, dtype="float32")[city_to_id[city]]
        city_features = np.repeat(
            city_id.reshape(1, -1), lookback, axis=0
        )
        last_input = np.concatenate(
            [scaled_last, city_features], axis=1
        ).reshape(1, lookback, 2 + n_cities)

        next_scaled = model.predict(last_input, verbose=0)
        next_values = scaler.inverse_transform(next_scaled)[0]

        results[city] = {
            "city": city,
            "metrics": metrics,
            "next_day_prediction": {
                "pm25": float(next_values[0]),
                "no2": float(next_values[1]),
            },
            "y_true": city_true,
            "y_pred": city_pred,
            "dates": test_dates[city],
        }

    model.save(MODELS_DIR / "lstm_multi_city.keras")
    joblib.dump(scaler, MODELS_DIR / "lstm_multi_city_scaler.joblib")
    joblib.dump(city_to_id, MODELS_DIR / "lstm_multi_city_mapping.joblib")

    # Courbe de perte globale.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["loss"], label="Train")
    ax.plot(history.history["val_loss"], label="Validation")
    ax.set_title("LSTM multi-villes — perte MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_multi_city_loss.png", dpi=140)
    plt.close(fig)

    return {
        "model": model,
        "scaler": scaler,
        "cities": cities,
        "results": results,
        "history": history.history,
        "lookback": lookback,
    }


def train_lstm(
    df: pd.DataFrame,
    city: str = "Delhi",
    lookback: int = 14,
    epochs: int = 20,
    batch_size: int = 32,
    verbose: int = 0,
) -> dict:
    """Compatibilité avec main.py : entraîne le modèle global."""
    trained = train_lstm_all_cities(
        df,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )

    match = next(
        (name for name in trained["results"]
         if name.lower() == str(city).lower()),
        None,
    )

    if match is None:
        raise ValueError(f"Aucun résultat LSTM disponible pour {city}.")

    result = dict(trained["results"][match])
    result.update({
        "model": trained["model"],
        "scaler": trained["scaler"],
        "history": trained["history"],
    })
    return result


def print_report(result: dict) -> None:
    print(f"=== LSTM multi-villes — {result['city']} ===")
    for name, metrics in result["metrics"].items():
        print(
            f"{name.upper()}: R²={metrics['r2']:.3f} | "
            f"MAE={metrics['mae']:.2f} | RMSE={metrics['rmse']:.2f}"
        )
    print("Prévision J+1:", result["next_day_prediction"])

def load_lstm_artifacts():
    """Charge le modèle multi-villes déjà entraîné."""
    from tensorflow.keras.models import load_model

    model_path = MODELS_DIR / "lstm_multi_city.keras"
    scaler_path = MODELS_DIR / "lstm_multi_city_scaler.joblib"
    mapping_path = MODELS_DIR / "lstm_multi_city_mapping.joblib"

    if not all(p.exists() for p in [model_path, scaler_path, mapping_path]):
        raise FileNotFoundError("Fichiers LSTM multi-villes introuvables.")

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    city_to_id = joblib.load(mapping_path)

    return model, scaler, city_to_id


def predict_city_lstm(df: pd.DataFrame, city: str):
    """Prévoit PM2.5 et NO2 pour une ville sans réentraîner le modèle."""

    model, scaler, city_to_id = load_lstm_artifacts()

    match = next(
        (name for name in city_to_id if name.lower() == city.lower()),
        None,
    )

    if match is None:
        raise ValueError(f"Ville inconnue : {city}")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")

    city_df = (
        work[work["city"].astype(str) == match]
        .sort_values("date")
        .dropna(subset=["pm25", "no2"])
    )

    lookback = 14

    if len(city_df) < lookback:
        raise ValueError(f"Pas assez de données pour {match}")

    values = city_df[["pm25", "no2"]].tail(lookback).to_numpy(
        dtype="float32"
    )

    scaled_values = scaler.transform(values)

    n_cities = len(city_to_id)
    city_id = np.eye(n_cities, dtype="float32")[city_to_id[match]]

    city_features = np.repeat(
        city_id.reshape(1, -1), lookback, axis=0
    )

    model_input = np.concatenate(
        [scaled_values, city_features], axis=1
    ).reshape(1, lookback, 2 + n_cities)

    prediction_scaled = model.predict(model_input, verbose=0)
    prediction = scaler.inverse_transform(prediction_scaled)[0]

    return {
        "city": match,
        "next_day_prediction": {
            "pm25": max(0.0, float(prediction[0])),
            "no2": max(0.0, float(prediction[1])),
        },
    }

from functools import lru_cache


@lru_cache(maxsize=1)
def load_lstm_artifacts():
    """
    Charge le modèle LSTM multi-villes déjà entraîné.
    Le modèle est chargé une seule fois.
    """
    from tensorflow.keras.models import load_model

    model_path = MODELS_DIR / "lstm_multi_city.keras"
    scaler_path = MODELS_DIR / "lstm_multi_city_scaler.joblib"
    mapping_path = MODELS_DIR / "lstm_multi_city_mapping.joblib"

    required_files = [
        model_path,
        scaler_path,
        mapping_path,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Fichier LSTM introuvable : {file_path}"
            )

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    city_to_id = joblib.load(mapping_path)

    print("LSTM multi-city chargé avec succès.", flush=True)

    return model, scaler, city_to_id


def predict_city_lstm(df: pd.DataFrame, city: str):
    """
    Prévoit PM2.5 et NO2 pour une ville
    en utilisant le modèle déjà entraîné.
    """

    model, scaler, city_to_id = load_lstm_artifacts()

    # Vérifier la ville
    match = next(
        (
            name for name in city_to_id
            if name.lower() == city.lower()
        ),
        None,
    )

    if match is None:
        raise ValueError(f"Ville inconnue pour le modèle LSTM : {city}")

    # Préparer les données de la ville
    work = df.copy()

    work["date"] = pd.to_datetime(
        work["date"],
        errors="coerce",
    )

    city_df = work[
        work["city"].astype(str) == match
    ].copy()

    city_df = (
        city_df
        .sort_values("date")
        .dropna(subset=["pm25", "no2"])
    )

    lookback = 14

    if len(city_df) < lookback:
        raise ValueError(
            f"Pas assez de données pour la ville {match}"
        )

    # Les 14 dernières observations
    values = (
        city_df[["pm25", "no2"]]
        .tail(lookback)
        .to_numpy(dtype="float32")
    )

    scaled_values = scaler.transform(values)

    # Encodage de la ville
    n_cities = len(city_to_id)

    city_id = np.eye(
        n_cities,
        dtype="float32",
    )[city_to_id[match]]

    city_features = np.repeat(
        city_id.reshape(1, -1),
        lookback,
        axis=0,
    )

    # Préparer l'entrée du LSTM
    model_input = np.concatenate(
        [scaled_values, city_features],
        axis=1,
    )

    model_input = model_input.reshape(
        1,
        lookback,
        2 + n_cities,
    )

    # Prédiction
    prediction_scaled = model.predict(
        model_input,
        verbose=0,
    )

    prediction = scaler.inverse_transform(
        prediction_scaled
    )[0]

    return {
        "city": match,
        "next_day_prediction": {
            "pm25": max(0.0, float(prediction[0])),
            "no2": max(0.0, float(prediction[1])),
        },
    }
