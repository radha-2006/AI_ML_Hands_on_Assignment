"""
Hands-on Assignment 5: Gated Recurrent Unit (GRU)
Task: Time-series forecasting on a noisy sine wave using GRU
"""

import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense

# 1. Generate synthetic noisy sine wave data
np.random.seed(42)
timesteps = np.linspace(0, 100, 1000)
data = np.sin(timesteps) + np.random.normal(0, 0.1, size=timesteps.shape)


# 2. Prepare sequences
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


SEQ_LENGTH = 30
X, y = create_sequences(data, SEQ_LENGTH)
X = X.reshape((X.shape[0], X.shape[1], 1))

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 3. Build GRU model
model = Sequential([
    GRU(50, activation="tanh", input_shape=(SEQ_LENGTH, 1)),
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
plt.title("GRU: Noisy Sine Wave Prediction")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend()
plt.savefig("gru_predictions.png")

print(f"\nFinal training loss: {history.history['loss'][-1]:.4f}")
print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
print("Saved prediction plot to gru_predictions.png")
