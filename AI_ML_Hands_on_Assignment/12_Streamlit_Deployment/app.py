"""
Hands-on Assignment 12: Streamlit Deployment
A simple Sentiment Analysis web app using Streamlit + Hugging Face Transformers.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
from transformers import pipeline

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬", layout="centered")


@st.cache_resource
def load_model():
    """Load the pretrained sentiment-analysis pipeline once and cache it."""
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )


classifier = load_model()

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review (or any text) below and click **Analyze Sentiment**.")

text_input = st.text_area("Your review:", height=150, placeholder="Type your review here...")

if st.button("Analyze Sentiment"):
    if not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing..."):
            result = classifier(text_input)[0]

        label = result["label"]
        score = result["score"]

        if label == "POSITIVE":
            st.success(f"Sentiment: {label} 😊")
        else:
            st.error(f"Sentiment: {label} 😞")

        st.write(f"Confidence: **{score * 100:.2f}%**")

        # Simple bar chart of confidence
        chart_data = pd.DataFrame({
            "Sentiment": [label],
            "Confidence": [score],
        }).set_index("Sentiment")

        st.bar_chart(chart_data)

st.markdown("---")
st.caption("Model: distilbert-base-uncased-finetuned-sst-2-english (Hugging Face)")
