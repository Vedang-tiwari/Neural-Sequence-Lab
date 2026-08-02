# Neural Sequence Lab

Neural Sequence Lab is a starter workspace for experimenting with sequence models, including RNN, LSTM, and GRU architectures.

## Project Structure

```text
Neural-Sequence-Lab/
├── data/
├── notebook/
│   └── EDA.ipynb
├── src/
│   ├── preprocess.py
│   ├── train_rnn.py
│   ├── train_lstm.py
│   ├── train_gru.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── images/
├── app.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Suggested Workflow

1. Put raw datasets in `data/`.
2. Explore the data in `notebook/EDA.ipynb`.
3. Add preprocessing logic in `src/preprocess.py`.
4. Train models with `src/train_rnn.py`, `src/train_lstm.py`, or `src/train_gru.py`.
5. Store trained model files in `models/`.
6. Evaluate and run predictions with `src/evaluate.py` and `src/predict.py`.
7. Launch the Streamlit app with:

```bash
streamlit run app.py
```
