# 8. Transformers (Built from Scratch)

**Dataset:** IMDB Movie Reviews

**Goal:** Understand the building blocks of the Transformer architecture
(Token + Positional Embeddings, Multi-Head Self-Attention, Feed-Forward
layers, Layer Normalization) by implementing a small Transformer Encoder
for binary sentiment classification using Keras layers directly — no
high-level Hugging Face model is used here (that's covered in the BERT
and GPT folders).

**Architecture:**
- Token Embedding + Positional Embedding
- Transformer Encoder block (Multi-Head Attention + Feed-Forward + LayerNorm + residual connections)
- GlobalAveragePooling1D
- Dense(1, sigmoid)

**Run:**
```bash
python transformer_model.py
```
