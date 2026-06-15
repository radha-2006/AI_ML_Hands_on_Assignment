# AI/ML Hands-on Assignment – Batch 1

This folder contains hands-on implementations for the topics assigned by TekWorks:

| # | Topic | Folder |
|---|-------|--------|
| 1 | Artificial Neural Network (ANN) | 01_ANN |
| 2 | Convolutional Neural Network (CNN) | 02_CNN |
| 3 | Recurrent Neural Network (RNN) | 03_RNN |
| 4 | Long Short-Term Memory (LSTM) | 04_LSTM |
| 5 | Gated Recurrent Unit (GRU) | 05_GRU |
| 6 | Bidirectional LSTM | 06_Bidirectional_LSTM |
| 7 | Sentiment Analysis using LSTM | 07_Sentiment_Analysis_LSTM |
| 8 | Transformers | 08_Transformers |
| 9 | BERT | 09_BERT |
| 10 | GPT | 10_GPT |
| 11 | Simple Frontend | 11_Simple_Frontend |
| 12 | Streamlit Deployment | 12_Streamlit_Deployment |

## How to use

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Each numbered folder is self-contained and includes:
   - The main Python script implementing the model
   - A README explaining the dataset, architecture, and how to run it

3. Run any script with:
   ```bash
   python <script_name>.py
   ```

4. For the Streamlit app:
   ```bash
   streamlit run 12_Streamlit_Deployment/app.py
   ```

5. For the frontend, simply open `11_Simple_Frontend/index.html` in a browser.

## Notes

- Models 1–8 use **TensorFlow / Keras** with built-in datasets (Iris, MNIST,
  IMDB) or synthetic data, so they run without external downloads beyond the
  first auto-download of MNIST/IMDB by Keras.
- Models 9–10 (BERT, GPT) use **Hugging Face `transformers`**. The first run
  downloads pretrained model weights, so an internet connection is required.
- Training epochs are kept small so scripts finish quickly on a CPU. Increase
  `epochs` for better accuracy/results.
- Each folder's script is self-contained — you can run them independently,
  in any order.
