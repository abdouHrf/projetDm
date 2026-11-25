"""
LSTM — prévision temporelle des concentrations PM2.5 / NO2.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"


def _build_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback : i])
        y.append(values[i])
    return np.asarray(X), np.asarray(y)


def prepare_city_series(
    df: pd.DataFrame,
    city: str = "Delhi",
    targets: tuple[str, ...] = ("pm25", "no2"),
    lookback: int = 14,
    train_ratio: float = 0.8,
) -> dict:
    available = df["city"].dropna().astype(str)
    match = available[available.str.lower() == str(city).lower()]
    if match.empty:
        city = available.value_counts().index[0]
    else:
        city = match.iloc[0]

    city_df = (
        df[df["city"] == city]
        .sort_values("date")
        .dropna(subset=list(targets))
        .reset_index(drop=True)
    )
    if len(city_df) < lookback + 50:
        fallback = (
            df.dropna(subset=list(targets))["city"].value_counts().index[0]
        )
        city = fallback
        city_df = (
            df[df["city"] == city]
            .sort_values("date")
            .dropna(subset=list(targets))
            .reset_index(drop=True)
        )
    if len(city_df) < lookback + 50:
        raise ValueError(f"Pas assez de données pour {city} (n={len(city_df)}).")

    series = city_df[list(targets)].values.astype("float32")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = _build_sequences(scaled, lookback)
    split = int(len(X) * train_ratio)
    return {
        "city": city,
        "dates": city_df["date"].iloc[lookback:].reset_index(drop=True),
        "scaler": scaler,
        "X_train": X[:split],
        "y_train": y[:split],
        "X_test": X[split:],
        "y_test": y[split:],
        "lookback": lookback,
        "targets": targets,
    }


def build_lstm(lookback: int, n_features: int):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    model = Sequential(
        [
            LSTM(64, return_sequences=True, input_shape=(lookback, n_features)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(n_features),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def train_lstm(
    df: pd.DataFrame,
    city: str = "Delhi",
    lookback: int = 14,
    epochs: int = 25,
    batch_size: int = 32,
    verbose: int = 0,
) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_city_series(df, city=city, lookback=lookback)
    city = data["city"]
    n_features = len(data["targets"])
    model = build_lstm(lookback, n_features)

    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_test"], data["y_test"]),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )

    pred_scaled = model.predict(data["X_test"], verbose=0)
    y_true = data["scaler"].inverse_transform(data["y_test"])
    y_pred = data["scaler"].inverse_transform(pred_scaled)

    metrics = {}
    for i, name in enumerate(data["targets"]):
        metrics[name] = {
            "r2": r2_score(y_true[:, i], y_pred[:, i]),
            "mae": mean_absolute_error(y_true[:, i], y_pred[:, i]),
            "rmse": float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))),
        }

    model.save(MODELS_DIR / f"lstm_{city.lower()}.keras")

    # Courbe de perte
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.history["loss"], label="train")
    ax.plot(history.history["val_loss"], label="validation")
    ax.set_title(f"LSTM {city} — perte MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"lstm_{city.lower()}_loss.png", dpi=140)
    plt.close(fig)

    # Prévisions vs réel
    test_dates = data["dates"].iloc[-len(y_true) :].reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, i, name, color in zip(
        axes, range(n_features), data["targets"], ["#1f4e79", "#c45c26"]
    ):
        ax.plot(test_dates, y_true[:, i], label=f"{name} réel", color=color, alpha=0.7)
        ax.plot(test_dates, y_pred[:, i], label=f"{name} LSTM", linestyle="--", color="black")
        ax.set_ylabel(name.upper())
        ax.legend(loc="upper right")
        ax.set_title(
            f"{city} — {name.upper()} | R²={metrics[name]['r2']:.3f} "
            f"RMSE={metrics[name]['rmse']:.2f}"
        )
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"lstm_{city.lower()}_forecast.png", dpi=140)
    plt.close(fig)

    # Dernière prévision (horizon 1 jour) pour aide à la décision
    last_seq = data["X_test"][-1:]
    next_scaled = model.predict(last_seq, verbose=0)
    next_values = data["scaler"].inverse_transform(next_scaled)[0]
    next_pred = {name: float(next_values[i]) for i, name in enumerate(data["targets"])}

    return {
        "model": model,
        "scaler": data["scaler"],
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "city": city,
        "next_day_prediction": next_pred,
        "history": history.history,
    }


def print_report(result: dict) -> None:
    print(f"=== LSTM — prévision temporelle ({result['city']}) ===")
    for name, m in result["metrics"].items():
        print(
            f"  {name.upper()}: R²={m['r2']:.3f} | MAE={m['mae']:.2f} | RMSE={m['rmse']:.2f}"
        )
    print("  Prévision J+1:", result["next_day_prediction"])
