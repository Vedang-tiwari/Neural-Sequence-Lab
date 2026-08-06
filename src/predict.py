"""
predict.py

Load a trained RNN/LSTM/GRU model and predict
the next Global Active Power value.

Author: Vedang
"""

import joblib
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model


class PowerPredictor:

    def __init__(self,
                 model_path,
                 feature_scaler_path,
                 target_scaler_path):

        self.model = load_model(model_path)

        self.feature_scaler = joblib.load(feature_scaler_path)

        self.target_scaler = joblib.load(target_scaler_path)

    def predict(self, input_sequence):
        """
        Parameters
        ----------
        input_sequence

        shape = (sequence_length, number_of_features)

        Example

        (60,6)

        Returns
        -------
        Predicted Global Active Power
        """

        input_sequence = np.array(input_sequence)

        scaled = self.feature_scaler.transform(
            input_sequence
        )

        scaled = scaled.reshape(
            1,
            scaled.shape[0],
            scaled.shape[1]
        )

        prediction = self.model.predict(
            scaled,
            verbose=0
        )

        prediction = self.target_scaler.inverse_transform(
            prediction
        )

        return prediction[0][0]


def load_latest_sequence(
    csv_path,
    feature_columns,
    sequence_length=60,
):
    """
    Loads the latest sequence from dataset.
    """

    df = pd.read_csv(
        csv_path,
        parse_dates=["Datetime"],
        index_col="Datetime",
    )

    latest = df[feature_columns].tail(
        sequence_length
    )

    return latest


if __name__ == "__main__":

    FEATURES = [
        "Voltage",
        "Global_reactive_power",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]

    predictor = PowerPredictor(

        model_path="../models/gru_model.keras",

        feature_scaler_path="../models/gru_feature_scaler.pkl",

        target_scaler_path="../models/gru_target_scaler.pkl",
    )

    latest_sequence = load_latest_sequence(

        "../data/processed/household_power_consumption.csv",

        FEATURES,

        sequence_length=60,
    )

    prediction = predictor.predict(
        latest_sequence
    )

    print("=" * 40)

    print("Next Minute Power Prediction")

    print(f"{prediction:.3f} kW")

    print("=" * 40)