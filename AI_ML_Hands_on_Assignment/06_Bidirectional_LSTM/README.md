# 6. Bidirectional LSTM

**Dataset:** IMDB Movie Reviews (built into Keras, auto-downloaded)

**Goal:** Classify movie reviews as positive/negative using a
Bidirectional LSTM, which reads sequences in both forward and backward
directions to capture context from both sides of each word.

**Architecture:**
- Embedding layer
- Bidirectional(LSTM(64))
- Dropout
- Dense(1, sigmoid)

**Run:**
```bash
python bilstm_model.py
```

Trains for 3 epochs, prints test accuracy, and saves
`bilstm_training_plot.png` with accuracy/loss curves.
