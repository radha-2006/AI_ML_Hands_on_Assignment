# 2. Convolutional Neural Network (CNN)

**Dataset:** MNIST handwritten digits (built into Keras, auto-downloaded)

**Goal:** Classify handwritten digits (0–9) using a CNN.

**Architecture:**
- Conv2D(32) + MaxPooling
- Conv2D(64) + MaxPooling
- Flatten + Dense(128) + Dropout
- Output: Dense(10, softmax)

**Run:**
```bash
python cnn_model.py
```

The script trains for 5 epochs, prints test accuracy, and saves
`cnn_predictions.png` showing sample predictions vs true labels.
