"""
Hands-on Assignment 7: Sentiment Analysis using LSTM
Dataset: IMDB Movie Reviews
Task: Build a sentiment classifier and test it on custom sentences
"""

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

VOCAB_SIZE = 10000
MAX_LEN = 200

# 1. Load IMDB dataset (already integer-encoded)
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

X_train = pad_sequences(X_train, maxlen=MAX_LEN)
X_test = pad_sequences(X_test, maxlen=MAX_LEN)

# 2. Build LSTM model
model = Sequential([
    Embedding(VOCAB_SIZE, 64, input_length=MAX_LEN),
    LSTM(64),
    Dropout(0.5),
    Dense(1, activation="sigmoid"),
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# 3. Train
history = model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=128,
    validation_split=0.2,
)

# 4. Evaluate
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {acc * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# 5. Predict sentiment for custom sentences
# Build the word -> index mapping from the IMDB dataset
word_index = imdb.get_word_index()


def encode_review(text, vocab_size=VOCAB_SIZE, max_len=MAX_LEN):
    """Convert a raw text review into a padded sequence of integers."""
    words = text.lower().split()
    # IMDB indices are offset by 3 (0,1,2 reserved for padding/start/unknown)
    encoded = [word_index.get(w, 2) + 3 for w in words]
    encoded = [idx if idx < vocab_size else 2 for idx in encoded]
    return pad_sequences([encoded], maxlen=max_len)


def predict_sentiment(text):
    seq = encode_review(text)
    prob = model.predict(seq, verbose=0)[0][0]
    label = "Positive" if prob >= 0.5 else "Negative"
    return label, prob


sample_reviews = [
    "This movie was absolutely fantastic, I loved every minute of it!",
    "Terrible plot and bad acting, complete waste of time.",
    "It was an okay movie, nothing special but watchable.",
]

print("\n--- Custom Predictions ---")
for review in sample_reviews:
    label, prob = predict_sentiment(review)
    print(f"Review: {review}")
    print(f"Predicted Sentiment: {label} (confidence: {prob:.2f})\n")
