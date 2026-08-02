"""Streamlit entry point for Neural Sequence Lab."""

from pathlib import Path

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"


def main() -> None:
    st.set_page_config(page_title="Neural Sequence Lab", layout="wide")
    st.title("Neural Sequence Lab")
    st.write("Train, compare, and inspect neural sequence models.")

    model_files = sorted(MODELS_DIR.glob("*"))
    if model_files:
        selected_model = st.selectbox("Saved models", [path.name for path in model_files])
        st.success(f"Selected model: {selected_model}")
    else:
        st.info("No trained models found yet. Add model artifacts to the models directory.")


if __name__ == "__main__":
    main()
