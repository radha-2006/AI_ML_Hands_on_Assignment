"""
Hands-on Assignment 3: Recurrent Neural Network (RNN)
Task: Time-series forecasting (sine wave prediction) using SimpleRNN
"""

import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# 1. Generate synthetic sine wave data
timesteps = np.linspace(0, 100, 1000)
data = np.sin(timesteps)


# 2. Prepare sequences
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


SEQ_LENGTH = 20
X, y = create_sequences(data, SEQ_LENGTH)
X = X.reshape((X.shape[0], X.shape[1], 1))

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 3. Build RNN model
model = Sequential([
    SimpleRNN(32, activation="tanh", input_shape=(SEQ_LENGTH, 1)),
    Dense(1),
])

model.compile(optimizer="adam", loss="mse")
model.summary()

# 4. Train
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test, y_test),
)

# 5. Predict and plot
predictions = model.predict(X_test)

plt.figure(figsize=(10, 4))
plt.plot(y_test, label="Actual")
plt.plot(predictions, label="Predicted")
plt.title("RNN: Sine Wave Prediction")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend()
plt.savefig("rnn_predictions.png")

print(f"\nFinal training loss: {history.history['loss'][-1]:.4f}")
print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
print("Saved prediction plot to rnn_predictions.png")
