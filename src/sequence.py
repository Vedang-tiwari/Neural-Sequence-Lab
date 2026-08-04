"""
sequence.py

Creates sliding window sequences for RNN, LSTM and GRU models.

Author: Vedang
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_features_target(
    df,
    feature_columns,
    target_column,
):
    """
    Splits dataframe into features and target.

    Returns:
        X_features
        y_target
    """

    X = df[feature_columns].values
    y = df[target_column].values.reshape(-1, 1)

    return X, y


def scale_data(X, y):
    """
    Scale features and target separately.

    Returns:
        X_scaled
        y_scaled
        feature_scaler
        target_scaler
    """

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    X_scaled = feature_scaler.fit_transform(X)
    y_scaled = target_scaler.fit_transform(y)

    return (
        X_scaled,
        y_scaled,
        feature_scaler,
        target_scaler,
    )


def create_sequences(
    X,
    y,
    sequence_length=60,
):
    """
    Creates sliding window sequences.

    Example

    timestep 0-59  ---> predict timestep 60
    timestep 1-60  ---> predict timestep 61
    ...

    Returns

    X_seq :
        (samples, sequence_length, features)

    y_seq :
        (samples,)
    """

    X_seq = []
    y_seq = []

    for i in range(sequence_length, len(X)):

        X_seq.append(
            X[i-sequence_length:i]
        )

        y_seq.append(
            y[i]
        )

    return (
        np.array(X_seq),
        np.array(y_seq),
    )


def train_test_split_sequence(
    X,
    y,
    train_ratio=0.8,
):
    """
    Time-based split.

    No shuffling!
    """

    split_index = int(len(X) * train_ratio)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


def prepare_data(
    df,
    feature_columns,
    target_column,
    sequence_length=60,
):
    """
    Complete preprocessing pipeline.

    Returns

    X_train
    X_test
    y_train
    y_test
    feature_scaler
    target_scaler
    """

    X, y = load_features_target(
        df,
        feature_columns,
        target_column,
    )

    (
        X,
        y,
        feature_scaler,
        target_scaler,
    ) = scale_data(X, y)

    X, y = create_sequences(
        X,
        y,
        sequence_length,
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split_sequence(
        X,
        y,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        feature_scaler,
        target_scaler,
    )