# 5. Gated Recurrent Unit (GRU)

**Dataset:** Synthetic noisy sine wave (same as the LSTM task)

**Goal:** Solve the same forecasting problem as the LSTM task using a
GRU layer — GRUs are computationally lighter than LSTMs (fewer gates)
while often achieving similar performance.

**Architecture:**
- GRU(50)
- Dense(1) — regression output

**Run:**
```bash
python gru_model.py
```

Produces `gru_predictions.png` comparing actual vs predicted values.
