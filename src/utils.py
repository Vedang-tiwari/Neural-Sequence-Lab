"""
utils.py

Common utility functions used across the project.

Author: Vedang
"""

import os
import random
import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# =====================================================
# Random Seed
# =====================================================

def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =====================================================
# Directory Utilities
# =====================================================

def create_directory(path: str):
    """
    Create directory if it doesn't exist.
    """

    os.makedirs(path, exist_ok=True)


# =====================================================
# Save / Load Scalers
# =====================================================

def save_scaler(scaler, filepath):
    """
    Save sklearn scaler.
    """

    joblib.dump(scaler, filepath)


def load_scaler(filepath):
    """
    Load sklearn scaler.
    """

    return joblib.load(filepath)


# =====================================================
# Save / Load Model
# =====================================================

def save_model(model, filepath):
    """
    Save keras model.
    """

    model.save(filepath)


def load_saved_model(filepath):
    """
    Load keras model.
    """

    return tf.keras.models.load_model(filepath)


# =====================================================
# Plot Training History
# =====================================================

def plot_history(history, save_path=None):
    """
    Plot training and validation loss.
    """

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Training History")

    plt.legend()

    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# =====================================================
# Plot Predictions
# =====================================================

def plot_predictions(
    actual,
    predicted,
    title="Prediction",
    save_path=None,
):
    """
    Plot actual vs predicted values.
    """

    plt.figure(figsize=(14, 5))

    plt.plot(
        actual,
        label="Actual",
        linewidth=2
    )

    plt.plot(
        predicted,
        label="Prediction"
    )

    plt.title(title)

    plt.xlabel("Time")

    plt.ylabel("Global Active Power")

    plt.legend()

    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# =====================================================
# Model Information
# =====================================================

def print_model_info(model):
    """
    Print model summary and parameter count.
    """

    model.summary()

    print("\nTrainable Parameters:")

    print(model.count_params())


# =====================================================
# Metric Printer
# =====================================================

def print_metrics(
    mae,
    rmse,
    r2,
    mape,
):
    """
    Pretty print evaluation metrics.
    """

    print("-" * 45)

    print(f"MAE  : {mae:.4f}")

    print(f"RMSE : {rmse:.4f}")

    print(f"R²   : {r2:.4f}")

    print(f"MAPE : {mape:.2f}%")

    print("-" * 45)