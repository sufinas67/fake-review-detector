from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load the advanced model
model_path = 'models/advanced_ensemble_model.pkl'
if os.path.exists(model_path):
    model_data = joblib.load(model_path)
    model = model_data['ensemble']
    scaler = model_data['scaler']
    feature_columns = model_data['feature_columns']
    print("✅ Advanced model loaded successfully!")
else:
    print("❌ Model not found! Train the model first.")
    model = None

def extract_features_from_input(review_text, rating, account_age, total_reviews, 
                                days_since_last, verified, helpful, same_ip):
    """Extract features for prediction"""
    
    features = pd.DataFrame()
    
    # Behavioral features
    features['account_age'] = [account_age]
    features['new_account'] = [1 if account_age < 30 else 0]
    features['total_reviews'] = [total_reviews]
    features['reviews_per_day'] = [total_reviews / (account_age + 1)]
    features['days_since_last'] = [days_since_last]
    features['review_burst'] = [1 if days_since_last < 2 else 0]
    features['rating'] = [rating]
    features['extreme_rating'] = [1 if rating in [1, 5] else 0]
    features['verified'] = [verified]
    features['helpful'] = [helpful]
    features['same_ip'] = [same_ip]
    
    # Text features
    features['length'] = [len(review_text)]
    features['word_count'] = [len(review_text.split())]
    features['exclamations'] = [review_text.count('!')]
    features['questions'] = [review_text.count('?')]
    
    caps_count = sum(1 for c in review_text if c.isupper())
    features['caps_ratio'] = [caps_count / (len(review_text) + 1)]
    features['excessive_exclamations'] = [1 if review_text.count('!') > 3 else 0]
    
    # Ensure all feature columns are present
    for col in feature_columns:
        if col not in features.columns:
            features[col] = 0
    
    # Reorder columns to match training
    features = features[feature_columns]
    
    return features

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>🚀 Fake Review Detector</title>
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
            }
            .form-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
            }
            input, textarea, select {
                width: 100%;
                padding: 10px;
                border: 2px solid #ddd;
                border-radius: 5px;
                font-size: 16px;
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
            }
            .result {
                margin-top: 30px;
                padding: 20px;
                border-radius: 5px;
                text-align: center;
                font-size: 24px;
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
                    <option value="5">5 ★</option>
                    <option value="4">4 ★</option>
                    <option value="3">3 ★</option>
                    <option value="2">2 ★</option>
                    <option value="1">1 ★</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Account Age (days):</label>
                <input type="number" id="account_age" value="365">
            </div>
            
            <div class="form-group">
                <label>Total Reviews:</label>
                <input type="number" id="total_reviews" value="50">
            </div>
            
            <div class="form-group">
                <label>Days Since Last Review:</label>
                <input type="number" id="days_since_last" value="7">
            </div>
            
            <div class="form-group">
                <label>Verified Purchase:</label>
                <select id="verified">
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Helpful Votes:</label>
                <input type="number" id="helpful_votes" value="5">
            </div>
            
            <div class="form-group">
                <label>Same IP/Device:</label>
                <select id="same_ip">
                    <option value="0">No</option>
                    <option value="1">Yes</option>
                </select>
            </div>
            
            <button onclick="predict()">Check Review</button>
            
            <div id="result" class="result"></div>
        </div>

        <script>
        function predict() {
            const data = {
                review_text: document.getElementById('review_text').value,
                rating: parseInt(document.getElementById('rating').value),
                account_age: parseInt(document.getElementById('account_age').value),
                total_reviews: parseInt(document.getElementById('total_reviews').value),
                days_since_last: parseInt(document.getElementById('days_since_last').value),
                verified: parseInt(document.getElementById('verified').value),
                helpful: parseInt(document.getElementById('helpful_votes').value),
                same_ip: parseInt(document.getElementById('same_ip').value)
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
                    resultDiv.innerHTML = '❌ FAKE REVIEW DETECTED!<br>Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
                } else {
                    resultDiv.className = 'result genuine';
                    resultDiv.innerHTML = '✅ GENUINE REVIEW<br>Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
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
        data = request.get_json()
        
        features = extract_features_from_input(
            data['review_text'],
            data['rating'],
            data['account_age'],
            data['total_reviews'],
            data['days_since_last'],
            data['verified'],
            data['helpful'],
            data['same_ip']
        )
        
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        return jsonify({
            'is_fake': bool(prediction),
            'confidence': float(max(probability))
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Fake Review Detector...")
    print("="*50)
    print("\n🌐 Open: http://127.0.0.1:5000")
    print("📝 Press CTRL+C to stop")
    print("="*50)
    app.run(debug=True, port=5000)