# 9. BERT (Bidirectional Encoder Representations from Transformers)

**Library:** Hugging Face `transformers`

**Goal:**
- **Part A:** Use a pretrained BERT-family model to perform sentiment
  analysis on custom sentences (zero-shot, no training required).
- **Part B:** See a commented template of how you would fine-tune
  `bert-base-uncased` on a custom text classification dataset using the
  Hugging Face `Trainer` API.

**Part A** uses `distilbert-base-uncased-finetuned-sst-2-english`, a
DistilBERT model already fine-tuned for sentiment analysis — fast and
accurate out of the box.

**Part B** is commented out by default since full fine-tuning needs more
compute/time. Uncomment it (and install the `datasets` package) to run
a real fine-tuning job.

**Run:**
```bash
python bert_model.py
```

> Note: the first run downloads pretrained model weights, so an internet
> connection is required.
