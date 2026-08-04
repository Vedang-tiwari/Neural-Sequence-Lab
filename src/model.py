"""
model.py

Contains model architectures for:
1. Simple RNN
2. LSTM
3. GRU

Author: Vedang
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    SimpleRNN,
    LSTM,
    GRU,
    Dense,
    Dropout,
)
from tensorflow.keras.optimizers import Adam


def build_model(
    model_type: str,
    input_shape: tuple,
    units: int = 64,
    dropout_rate: float = 0.2,
    learning_rate: float = 0.001,
):
    """
    Builds a neural network model.

    Parameters
    ----------
    model_type : str
        "rnn", "lstm", or "gru"

    input_shape : tuple
        (sequence_length, number_of_features)

    units : int
        Number of recurrent units

    dropout_rate : float

    learning_rate : float

    Returns
    -------
    Compiled Keras model
    """

    model = Sequential()

    # -------------------------
    # Recurrent Layer
    # -------------------------

    if model_type.lower() == "rnn":

        model.add(
            SimpleRNN(
                units,
                input_shape=input_shape,
            )
        )

    elif model_type.lower() == "lstm":

        model.add(
            LSTM(
                units,
                input_shape=input_shape,
            )
        )

    elif model_type.lower() == "gru":

        model.add(
            GRU(
                units,
                input_shape=input_shape,
            )
        )

    else:

        raise ValueError(
            "model_type must be one of: rnn, lstm, gru"
        )

    # -------------------------
    # Dense Layers
    # -------------------------

    model.add(
        Dropout(dropout_rate)
    )

    model.add(
        Dense(
            32,
            activation="relu"
        )
    )

    model.add(
        Dense(1)
    )

    # -------------------------
    # Compile
    # -------------------------

    model.compile(
        optimizer=Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=[
            "mae",
            "mape"
        ],
    )

    return model


def print_model_summary(model):
    """
    Prints model summary.
    """

    model.summary()






"""
from model import build_model

model = build_model(
    model_type="rnn",
    input_shape=(60, 6),
)
"""

"""
model = build_model(
    model_type="lstm",
    input_shape=(60, 6),
)
"""

"""
model = build_model(
    model_type="gru",
    input_shape=(60, 6),
)"""


















































