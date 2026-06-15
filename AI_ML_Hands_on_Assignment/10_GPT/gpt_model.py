"""
Hands-on Assignment 10: GPT
Task: Text generation using a pretrained GPT-2 model
"""

from transformers import pipeline, set_seed

set_seed(42)

# 1. Load text-generation pipeline with GPT-2
generator = pipeline("text-generation", model="gpt2")

# 2. Generate text from a few prompts
prompts = [
    "Artificial Intelligence will change the future by",
    "The best way to learn deep learning is",
    "Once upon a time in a small village,",
]

for prompt in prompts:
    print(f"Prompt: {prompt}")
    outputs = generator(
        prompt,
        max_length=50,
        num_return_sequences=1,
        truncation=True,
    )
    print(f"Generated: {outputs[0]['generated_text']}\n")
    print("-" * 80)
