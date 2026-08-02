"""Evaluate trained sequence models."""

import argparse


def evaluate(model_path: str, data_path: str) -> None:
    """Evaluate a saved model against a dataset."""
    raise NotImplementedError("Add evaluation logic here.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained sequence model.")
    parser.add_argument("--model", required=True, help="Path to a saved model.")
    parser.add_argument("--data", required=True, help="Path to the evaluation dataset.")
    args = parser.parse_args()

    evaluate(args.model, args.data)


if __name__ == "__main__":
    main()
