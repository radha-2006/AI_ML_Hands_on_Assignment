# 1. Artificial Neural Network (ANN)

**Dataset:** Iris flower dataset (built into scikit-learn)

**Goal:** Classify iris flowers into 3 species using a simple feed-forward
neural network (Dense layers only).

**Architecture:**
- Input layer (4 features)
- Hidden layer 1: 16 neurons, ReLU
- Hidden layer 2: 8 neurons, ReLU
- Output layer: 3 neurons, Softmax

**Run:**
```bash
python ann_model.py
```

The script prints training progress and final test accuracy, and saves a
plot `ann_training_plot.png` showing accuracy/loss curves.
