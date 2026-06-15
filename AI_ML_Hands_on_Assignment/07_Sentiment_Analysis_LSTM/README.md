# 7. Sentiment Analysis using LSTM

**Dataset:** IMDB Movie Reviews

**Goal:** Build an end-to-end sentiment analysis pipeline using a plain
(unidirectional) LSTM, including a helper function to predict sentiment
for any custom review text typed by the user.

**Architecture:**
- Embedding layer
- LSTM(64)
- Dropout
- Dense(1, sigmoid)

**Run:**
```bash
python sentiment_lstm.py
```

The script trains the model, evaluates it on the test set, and then runs
predictions on a few custom sample sentences (printed at the end).
