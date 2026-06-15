"""
Hands-on Assignment 2: Convolutional Neural Network (CNN)
Dataset: MNIST Handwritten Digits
Task: Image classification using CNN
"""

import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# 1. Load data
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 2. Preprocess
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

y_train_labels = y_test.copy()  # keep original labels for plotting later (test set)
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# 3. Build CNN
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 4. Train
history = model.fit(
    X_train, y_train_cat,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
)

# 5. Evaluate
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {acc * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# 6. Visualize predictions on a few test images
preds = model.predict(X_test[:9])

plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Pred: {np.argmax(preds[i])}, True: {y_test_labels[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("cnn_predictions.png")
print("\nSaved sample predictions to cnn_predictions.png")
