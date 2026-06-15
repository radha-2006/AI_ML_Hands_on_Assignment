# 12. Streamlit Deployment

A Streamlit web app that deploys a sentiment analysis model with an
interactive UI. It uses a pretrained Hugging Face sentiment-analysis
pipeline (DistilBERT) so it works immediately without needing to train
or load any custom model files.

**Run locally:**
```bash
pip install streamlit transformers torch
streamlit run app.py
```

This opens a browser tab at `http://localhost:8501` where you can:
- Type or paste any text
- Click **Analyze Sentiment**
- See the predicted label (Positive/Negative) and confidence score
- View a simple bar chart of the confidence

**Deploying online (Streamlit Community Cloud):**
1. Push this folder to a GitHub repository.
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud), sign in with
   GitHub, and create a new app pointing to `app.py`.
3. Add a `requirements.txt` (already included) so Streamlit Cloud
   installs the right dependencies automatically.
