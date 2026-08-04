# Neural Sequence Lab

Neural Sequence Lab is a starter workspace for experimenting with sequence models, including RNN, LSTM, and GRU architectures.

## Project Structure

```text
Neural-Sequence-Lab/
│
├── .venv/
│
├── data/
│   ├── raw/
│   │    household_power_consumption.txt
│   │
│   └── processed/
│        household_power_consumption.csv
│
├── notebook/
│      EDA.ipynb
│
├── src/
│      preprocess.py
│      sequence.py          ← Add
│      model.py             ← Add
│      train_rnn.py
│      train_lstm.py
│      train_gru.py
│      evaluate.py
│      predict.py
│
├── models/
│      rnn_model.keras
│      lstm_model.keras
│      gru_model.keras
│
│      rnn_feature_scaler.pkl
│      rnn_target_scaler.pkl
│
│      lstm_feature_scaler.pkl
│      lstm_target_scaler.pkl
│
│      gru_feature_scaler.pkl
│      gru_target_scaler.pkl
│
├── results/
│      model_comparison.csv
│      predictions.png
│      rmse_comparison.png
│
├── images/
│
├── app.py
│
├── requirements.txt
│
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
