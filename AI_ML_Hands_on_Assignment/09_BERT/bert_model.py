"""
Hands-on Assignment 9: BERT
Part A: Sentiment analysis using a pretrained BERT-family model (DistilBERT)
Part B: Sketch/template of fine-tuning BERT on a custom dataset
"""

from transformers import pipeline

# ----------------------------------------------------------------------
# Part A: Quick sentiment analysis using a pretrained BERT-based pipeline
# ----------------------------------------------------------------------
print("=== Part A: Pretrained BERT sentiment analysis ===\n")

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)

sample_texts = [
    "This product exceeded all my expectations, absolutely love it!",
    "The service was terrible and the staff were rude.",
    "It's an average experience, nothing too great or too bad.",
]

for text in sample_texts:
    result = classifier(text)[0]
    print(f"Text: {text}")
    print(f"Prediction: {result['label']} (score: {result['score']:.4f})\n")


# ----------------------------------------------------------------------
# Part B: Fine-tuning BERT on a custom dataset (sketch / template)
# ----------------------------------------------------------------------
"""
The block below shows the standard workflow for fine-tuning
`bert-base-uncased` for text classification using the Hugging Face
`Trainer` API. It is commented out because it requires a GPU and more
time to run end-to-end — but it shows the full pipeline you would use
in a real project.

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# 1. Load dataset (example: IMDB)
dataset = load_dataset("imdb")

# 2. Tokenize
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_fn(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize_fn, batched=True)

# 3. Load model
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)

# 4. Define training arguments
training_args = TrainingArguments(
    output_dir="./bert_finetuned",
    evaluation_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
)

# 5. Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
)

trainer.train()
"""

print("=== Part B: See the commented fine-tuning template inside this file ===")
