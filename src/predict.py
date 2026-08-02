"""Run predictions with trained sequence models."""

import argparse


def predict(model_path: str, values: list[float]) -> None:
    """Run inference with a saved model."""
    raise NotImplementedError("Add prediction logic here.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequence model predictions.")
    parser.add_argument("--model", required=True, help="Path to a saved model.")
    parser.add_argument("--values", nargs="+", type=float, required=True, help="Input sequence values.")
    args = parser.parse_args()

    predict(args.model, args.values)


if __name__ == "__main__":
    main()
