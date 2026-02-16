from flask import Flask, request, jsonify
import joblib
import numpy as np
import os
import sys

app = Flask(__name__)

# Load model
model_path = '/home/sufinas67/fake-review-detector/models/simple_model.pkl'
print(f"Loading model from: {model_path}", file=sys.stderr)

if os.path.exists(model_path):
    model = joblib.load(model_path)
    print(f"✅ Model loaded! Expects {model.n_features_in_} features", file=sys.stderr)
else:
    print(f"❌ Model not found!", file=sys.stderr)
    model = None

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fake Review Detector</title>
        <style>
            body { font-family: Arial; max-width: 600px; margin: 50px auto; padding: 20px; background: #f5f5f5; }
            .container { background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; text-align: center; }
            input, textarea, select { width: 100%; padding: 10px; margin: 10px 0; border: 1px solid #ddd; border-radius: 4px; }
            button { background: #007bff; color: white; padding: 12px; border: none; width: 100%; cursor: pointer; }
            .result { margin-top: 20px; padding: 20px; border-radius: 5px; text-align: center; display: none; }
            .genuine { background: #d4edda; color: #155724; display: block; }
            .fake { background: #f8d7da; color: #721c24; display: block; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔍 Fake Review Detector</h1>
            <textarea id="review_text" rows="4">I've been using this laptop for about 2 weeks now.</textarea>
            <select id="rating">
                <option value="5">5 ★</option>
                <option value="4" selected>4 ★</option>
                <option value="3">3 ★</option>
                <option value="2">2 ★</option>
                <option value="1">1 ★</option>
            </select>
            <input type="number" id="account_age" value="365" placeholder="Account age">
            <input type="number" id="total_reviews" value="50" placeholder="Total reviews">
            <input type="number" id="helpful_votes" value="5" placeholder="Helpful votes">
            <select id="verified">
                <option value="1">Verified</option>
                <option value="0" selected>Not Verified</option>
            </select>
            <button onclick="predict()">Check Review</button>
            <div id="result" class="result"></div>
        </div>
        <script>
        function predict() {
            fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    review_text: document.getElementById('review_text').value,
                    rating: parseInt(document.getElementById('rating').value),
                    account_age: parseInt(document.getElementById('account_age').value),
                    total_reviews: parseInt(document.getElementById('total_reviews').value),
                    verified: parseInt(document.getElementById('verified').value),
                    helpful: parseInt(document.getElementById('helpful_votes').value)
                })
            })
            .then(response => response.json())
            .then(data => {
                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'block';
                resultDiv.className = data.is_fake ? 'result fake' : 'result genuine';
                resultDiv.innerHTML = (data.is_fake ? '❌ FAKE' : '✅ GENUINE') + 
                    '<br>Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
            });
        }
        </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = np.array([[
            float(data['rating']),
            float(data['account_age']),
            float(data['total_reviews']),
            float(data['verified']),
            float(data['helpful']),
            float(data['review_text'].count('!')),
            float(len(data['review_text']))
        ]])
        
        if model is None:
            return jsonify({'is_fake': False, 'confidence': 0.5})
        
        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0]
        
        return jsonify({
            'is_fake': bool(pred),
            'confidence': float(max(prob))
        })
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return jsonify({'is_fake': False, 'confidence': 0.5})

if __name__ == '__main__':
    app.run()
