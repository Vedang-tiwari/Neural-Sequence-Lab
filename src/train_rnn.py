import os
import joblib
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sequence import prepare_data

# -----------------------------
# Configuration
# -----------------------------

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

# -----------------------------
# Load Dataset
# -----------------------------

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

os.makedirs("../models", exist_ok=True)

joblib.dump(feature_scaler, "../models/rnn_feature_scaler.pkl")
joblib.dump(target_scaler, "../models/rnn_target_scaler.pkl")

# -----------------------------
# Model
# -----------------------------

model = Sequential([
    SimpleRNN(64, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

callbacks = [
    EarlyStopping(
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "../models/rnn_model.keras",
        save_best_only=True
    )
]

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=64,
    callbacks=callbacks,
)

loss, mae = model.evaluate(X_test, y_test)

print(f"Test Loss : {loss:.4f}")
print(f"Test MAE  : {mae:.4f}")