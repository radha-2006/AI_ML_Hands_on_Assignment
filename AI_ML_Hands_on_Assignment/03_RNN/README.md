# 3. Recurrent Neural Network (RNN)

**Dataset:** Synthetic sine wave (generated in-code)

**Goal:** Predict the next value of a sine wave sequence using a
`SimpleRNN` layer — a classic introduction to sequence modelling.

**Architecture:**
- SimpleRNN(32)
- Dense(1) — regression output

**Run:**
```bash
python rnn_model.py
```

Produces `rnn_predictions.png` comparing actual vs predicted values on
the test split.
