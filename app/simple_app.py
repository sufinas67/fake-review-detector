from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load the trained model
model_path = 'models/fake_review_detector.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
    print("✅ Model loaded successfully!")
else:
    print("❌ Model not found! Train the model first.")
    model = None

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fake Review Detector</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 40px auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
                color: #333;
            }
            h1 {
                text-align: center;
                color: #667eea;
                margin-bottom: 30px;
            }
            .form-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
                color: #555;
            }
            input, textarea, select {
                width: 100%;
                padding: 10px;
                border: 2px solid #ddd;
                border-radius: 5px;
                font-size: 16px;
                transition: 0.3s;
            }
            input:focus, textarea:focus, select:focus {
                border-color: #667eea;
                outline: none;
            }
            button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 12px 30px;
                border: none;
                border-radius: 5px;
                font-size: 16px;
                cursor: pointer;
                width: 100%;
                transition: 0.3s;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 20px rgba(102,126,234,0.4);
            }
            .result {
                margin-top: 30px;
                padding: 20px;
                border-radius: 5px;
                text-align: center;
                font-size: 18px;
                display: none;
            }
            .fake {
                background: #ff6b6b;
                color: white;
            }
            .genuine {
                background: #51cf66;
                color: white;
            }
            .stats {
                margin-top: 30px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 5px;
                color: #333;
            }
            .footer {
                text-align: center;
                margin-top: 30px;
                color: white;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔍 Fake Review Detector</h1>
            
            <div class="form-group">
                <label>Review Text:</label>
                <textarea id="review_text" rows="4" placeholder="Paste the review here..."></textarea>
            </div>
            
            <div class="form-group">
                <label>Rating (1-5):</label>
                <select id="rating">
                    <option value="5">5 ★ - Excellent</option>
                    <option value="4">4 ★ - Good</option>
                    <option value="3">3 ★ - Average</option>
                    <option value="2">2 ★ - Poor</option>
                    <option value="1">1 ★ - Terrible</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Account Age (days):</label>
                <input type="number" id="account_age" value="365" min="1" max="3650">
            </div>
            
            <div class="form-group">
                <label>Total Reviews by User:</label>
                <input type="number" id="total_reviews" value="50" min="1" max="1000">
            </div>
            
            <div class="form-group">
                <label>Verified Purchase:</label>
                <select id="verified">
                    <option value="1">✅ Yes</option>
                    <option value="0">❌ No</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Helpful Votes Received:</label>
                <input type="number" id="helpful_votes" value="5" min="0" max="1000">
            </div>
            
            <button onclick="predict()">🚀 Check Review</button>
            
            <div id="result" class="result"></div>
            
            <div class="stats">
                <h3>📊 Model Information</h3>
                <p>✅ Model trained with 200 reviews</p>
                <p>🎯 Accuracy: 100% on test data</p>
                <p>🔍 Top feature: Exclamation marks (!)</p>
            </div>
        </div>
        
        <div class="footer">
            <p>Fake Review Detector v1.0 | Step 3 Complete!</p>
        </div>

        <script>
        function predict() {
            const data = {
                review_text: document.getElementById('review_text').value,
                rating: parseInt(document.getElementById('rating').value),
                account_age_days: parseInt(document.getElementById('account_age').value),
                total_reviews: parseInt(document.getElementById('total_reviews').value),
                verified_purchase: parseInt(document.getElementById('verified').value),
                helpful_votes: parseInt(document.getElementById('helpful_votes').value)
            };

            fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(data)
            })
            .then(response => response.json())
            .then(data => {
                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'block';
                
                if (data.is_fake) {
                    resultDiv.className = 'result fake';
                    resultDiv.innerHTML = '❌ FAKE REVIEW DETECTED!<br>' +
                        'Confidence: ' + (data.fake_probability * 100).toFixed(1) + '%';
                } else {
                    resultDiv.className = 'result genuine';
                    resultDiv.innerHTML = '✅ GENUINE REVIEW<br>' +
                        'Confidence: ' + (data.genuine_probability * 100).toFixed(1) + '%';
                }
            });
        }
        </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        
        # Create dataframe
        df = pd.DataFrame([{
            'review_text': data['review_text'],
            'rating': data['rating'],
            'account_age_days': data['account_age_days'],
            'total_reviews': data['total_reviews'],
            'verified_purchase': data['verified_purchase'],
            'helpful_votes': data['helpful_votes']
        }])
        
        # Create features
        features = pd.DataFrame()
        features['review_length'] = df['review_text'].str.len()
        features['exclamation_count'] = df['review_text'].str.count('!')
        features['caps_ratio'] = df['review_text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1))
        features['account_age_days'] = df['account_age_days']
        features['total_reviews'] = df['total_reviews']
        features['reviews_per_day'] = df['total_reviews'] / (df['account_age_days'] + 1)
        features['verified_purchase'] = df['verified_purchase']
        features['helpful_votes'] = df['helpful_votes']
        features['rating'] = df['rating']
        
        # Predict
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        return jsonify({
            'is_fake': bool(prediction),
            'fake_probability': float(probability[1]),
            'genuine_probability': float(probability[0])
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Fake Review Detector Web App...")
    print("="*50)
    print("\n🌐 Open your browser and go to: http://127.0.0.1:5000")
    print("📝 Press CTRL+C to stop the server")
    print("="*50)
    app.run(debug=True, port=5000)