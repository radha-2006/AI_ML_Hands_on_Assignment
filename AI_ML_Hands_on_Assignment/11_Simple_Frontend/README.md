# 11. Simple Frontend

A minimal HTML/CSS/JavaScript frontend that demonstrates how a UI can
collect user input (a movie review) and send it to a backend model
(e.g., the Sentiment Analysis LSTM, BERT, or the Streamlit app) for
prediction.

**Files:**
- `index.html` – page structure
- `style.css` – styling
- `script.js` – handles button click and prediction logic

**Run:**
Simply open `index.html` in any web browser. By default it shows a
*mock* prediction (since there is no backend server running), so the
page works standalone for demo purposes.

**Connecting to a real backend:**
1. Build a small Flask/FastAPI API that loads one of the trained models
   (e.g., from `07_Sentiment_Analysis_LSTM`) and exposes a `/predict`
   endpoint that accepts `{ "text": "..." }` and returns
   `{ "label": "Positive", "score": 0.93 }`.
2. In `script.js`, replace the `mockPredict()` call with the provided
   `realPredict()` function, which calls
   `http://localhost:5000/predict`.
