"""Train a simple RNN sequence model."""

import argparse


def train(data_path: str, output_path: str) -> None:
    """Train an RNN model and save it to disk."""
    raise NotImplementedError("Add RNN training logic here.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an RNN model.")
    parser.add_argument("--data", required=True, help="Path to the training dataset.")
    parser.add_argument("--output", default="models/rnn.keras", help="Model output path.")
    args = parser.parse_args()

    train(args.data, args.output)


if __name__ == "__main__":
    main()
