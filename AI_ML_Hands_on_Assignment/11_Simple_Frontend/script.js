const analyzeBtn = document.getElementById('analyzeBtn');
const reviewInput = document.getElementById('reviewInput');
const resultDiv = document.getElementById('result');
const resultLabel = document.getElementById('resultLabel');
const resultScore = document.getElementById('resultScore');

analyzeBtn.addEventListener('click', async () => {
    const text = reviewInput.value.trim();

    if (!text) {
        alert('Please type a review first!');
        return;
    }

    // --- OPTION 1: Mock prediction (works without any backend) ---
    const prediction = mockPredict(text);

    // --- OPTION 2: Real backend (uncomment and configure) ---
    // const prediction = await realPredict(text);

    showResult(prediction);
});

/**
 * Very simple rule-based mock predictor so the frontend works
 * standalone without a backend server.
 * Replace this with a call to your trained model's API (see realPredict).
 */
function mockPredict(text) {
    const positiveWords = ['good', 'great', 'excellent', 'love', 'amazing', 'fantastic', 'best', 'wonderful'];
    const negativeWords = ['bad', 'terrible', 'worst', 'hate', 'awful', 'boring', 'poor', 'disappointing'];

    const lower = text.toLowerCase();
    let score = 0.5;

    positiveWords.forEach(word => {
        if (lower.includes(word)) score += 0.1;
    });
    negativeWords.forEach(word => {
        if (lower.includes(word)) score -= 0.1;
    });

    score = Math.max(0, Math.min(1, score));
    const label = score >= 0.5 ? 'Positive' : 'Negative';

    return { label, score };
}

/**
 * Example of calling a real backend API (e.g., Flask/FastAPI serving
 * the Sentiment Analysis LSTM or BERT model).
 */
async function realPredict(text) {
    const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
    });
    const data = await response.json();
    return data; // expects { label, score }
}

function showResult({ label, score }) {
    resultDiv.classList.remove('hidden');
    resultLabel.textContent = `Sentiment: ${label}`;
    resultLabel.className = label === 'Positive' ? 'positive' : 'negative';
    resultScore.textContent = `Confidence: ${(score * 100).toFixed(1)}%`;
}
