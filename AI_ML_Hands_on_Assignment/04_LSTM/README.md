# 4. Long Short-Term Memory (LSTM)

**Dataset:** Synthetic noisy sine wave (generated in-code)

**Goal:** Predict future values of a noisy sine wave using an LSTM
network and compare it conceptually with the plain RNN from the
previous task — LSTMs handle longer-term dependencies and noise better.

**Architecture:**
- LSTM(50)
- Dense(1) — regression output

**Run:**
```bash
python lstm_model.py
```

Produces `lstm_predictions.png` comparing actual vs predicted values.
