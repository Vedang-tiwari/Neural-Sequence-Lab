"""
evaluate.py

Evaluates and compares:

1. Simple RNN
2. LSTM
3. GRU

Author: Vedang
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sequence import prepare_data

# -------------------------------------------------
# Configuration
# -------------------------------------------------

DATA_PATH = "../data/processed/household_power_consumption.csv"

FEATURES = [
    "Voltage",
    "Global_reactive_power",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

TARGET = "Global_active_power"

SEQUENCE_LENGTH = 60

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Datetime"],
    index_col="Datetime",
)

(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_scaler,
    target_scaler,
) = prepare_data(
    df,
    FEATURES,
    TARGET,
    sequence_length=SEQUENCE_LENGTH,
)

# -------------------------------------------------
# Inverse Transform Target
# -------------------------------------------------

y_true = target_scaler.inverse_transform(y_test)

# -------------------------------------------------
# Load Models
# -------------------------------------------------

models = {
    "RNN": load_model("../models/rnn_model.keras"),
    "LSTM": load_model("../models/lstm_model.keras"),
    "GRU": load_model("../models/gru_model.keras"),
}

results = []

# -------------------------------------------------
# Evaluate
# -------------------------------------------------

for name, model in models.items():

    pred = model.predict(X_test, verbose=0)

    pred = target_scaler.inverse_transform(pred)

    mae = mean_absolute_error(y_true, pred)

    rmse = np.sqrt(mean_squared_error(y_true, pred))

    r2 = r2_score(y_true, pred)

    mape = np.mean(
        np.abs((y_true - pred) / y_true)
    ) * 100

    results.append([
        name,
        mae,
        rmse,
        r2,
        mape,
    ])

# -------------------------------------------------
# Results Table
# -------------------------------------------------

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
    ],
)

print(results_df)

results_df.to_csv(
    "../results/model_comparison.csv",
    index=False,
)

# -------------------------------------------------
# Plot Comparison
# -------------------------------------------------

plt.figure(figsize=(8,5))

plt.bar(
    results_df["Model"],
    results_df["RMSE"]
)

plt.title("RMSE Comparison")

plt.ylabel("RMSE")

plt.savefig("../results/rmse_comparison.png")

plt.show()

# -------------------------------------------------
# Actual vs Prediction
# -------------------------------------------------

plt.figure(figsize=(15,6))

plt.plot(
    y_true[:300],
    label="Actual",
    linewidth=2,
)

colors = {
    "RNN": "orange",
    "LSTM": "green",
    "GRU": "red",
}

for name, model in models.items():

    pred = model.predict(
        X_test,
        verbose=0,
    )

    pred = target_scaler.inverse_transform(pred)

    plt.plot(
        pred[:300],
        label=name,
        alpha=.8,
    )

plt.title("Actual vs Predicted")

plt.legend()

plt.savefig("../results/predictions.png")

plt.show()

print("\nEvaluation Complete!")