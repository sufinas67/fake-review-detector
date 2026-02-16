from flask import Flask, request, jsonify

app = Flask(__name__)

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
                max-width: 600px; 
                margin: 50px auto; 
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
                margin: 5px 0; 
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
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 20px rgba(102,126,234,0.4);
            }
            .result { 
                margin-top: 20px; 
                padding: 20px; 
                border-radius: 5px; 
                text-align: center; 
                font-size: 20px; 
                display: none; 
            }
            .fake { 
                background: #ff6b6b; 
                color: white; 
                display: block; 
            }
            .genuine { 
                background: #51cf66; 
                color: white; 
                display: block; 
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
                <label>📝 Review Text:</label>
                <textarea id="review_text" rows="4" placeholder="Paste the review here...">OMG!!! This is the BEST product EVER!!! Absolutely amazing!!! 10/10!!! Must buy!!!</textarea>
            </div>
            
            <div class="form-group">
                <label>⭐ Rating:</label>
                <select id="rating">
                    <option value="5">5 ★ - Excellent</option>
                    <option value="4">4 ★ - Good</option>
                    <option value="3">3 ★ - Average</option>
                    <option value="2">2 ★ - Poor</option>
                    <option value="1">1 ★ - Terrible</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>👤 Account Age (days):</label>
                <input type="number" id="account_age" value="2" min="1" max="3650">
            </div>
            
            <div class="form-group">
                <label>📊 Total Reviews by User:</label>
                <input type="number" id="total_reviews" value="1" min="1" max="1000">
            </div>
            
            <div class="form-group">
                <label>✅ Verified Purchase:</label>
                <select id="verified">
                    <option value="0">❌ No</option>
                    <option value="1">✅ Yes</option>
                </select>
            </div>
            
            <button onclick="predict()">🚀 Check Review</button>
            
            <div id="result" class="result"></div>
        </div>
        
        <div class="footer">
            <p>Fake Review Detector v1.0 | Built with Flask</p>
        </div>

        <script>
        function predict() {
            const data = {
                review_text: document.getElementById('review_text').value,
                rating: parseInt(document.getElementById('rating').value),
                account_age: parseInt(document.getElementById('account_age').value),
                total_reviews: parseInt(document.getElementById('total_reviews').value),
                verified: parseInt(document.getElementById('verified').value)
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
                        'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
                } else {
                    resultDiv.className = 'result genuine';
                    resultDiv.innerHTML = '✅ GENUINE REVIEW<br>' +
                        'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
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
        
        # Simple rule-based detection
        review_text = data['review_text']
        exclamations = review_text.count('!')
        question_marks = review_text.count('?')
        all_caps = sum(1 for c in review_text if c.isupper()) / len(review_text) if len(review_text) > 0 else 0
        
        # Calculate fake score based on patterns
        fake_score = 0
        
        # Too many exclamation marks
        if exclamations > 3:
            fake_score += 0.3
        
        # All caps ratio high
        if all_caps > 0.3:
            fake_score += 0.2
        
        # New account with few reviews
        if data['account_age'] < 10:
            fake_score += 0.3
        
        # Unverified 5-star review
        if data['rating'] == 5 and data['verified'] == 0:
            fake_score += 0.3
        
        # Very few total reviews
        if data['total_reviews'] < 3:
            fake_score += 0.2
        
        # Determine if fake (score > 0.5)
        is_fake = fake_score > 0.5
        
        # Calculate confidence (cap at 0.95)
        confidence = min(fake_score + 0.2, 0.95) if is_fake else min(1 - fake_score + 0.2, 0.95)
        
        return jsonify({
            'is_fake': is_fake,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'is_fake': False, 'confidence': 0.5})

if __name__ == '__main__':
    app.run(debug=True, port=5000)