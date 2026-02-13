# SIMPLE TEST FOR YOUR FAKE REVIEW DETECTOR
import joblib
import pandas as pd
import numpy as np
import re

print("="*50)
print("🔍 TESTING YOUR FAKE REVIEW DETECTOR")
print("="*50)

# Load the model
try:
    model = joblib.load('fake_review_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    print("✅ Model loaded successfully!\n")
except:
    print("❌ Model not found! Please run high_accuracy_detector.py first")
    exit()

# Feature extraction function
def extract_advanced_features(text):
    features = {}
    text = str(text)
    text_lower = text.lower()
    
    features['length'] = len(text)
    features['word_count'] = len(text.split())
    features['avg_word_length'] = np.mean([len(w) for w in text.split()]) if text.split() else 0
    features['exclamation_count'] = text.count('!')
    features['question_count'] = text.count('?')
    features['capital_letters'] = sum(1 for c in text if c.isupper())
    features['punctuation_ratio'] = (text.count('!') + text.count('?') + text.count('.')) / (len(text) + 1)
    features['all_caps_words'] = sum(1 for w in text.split() if w.isupper() and len(w) > 1)
    features['repeat_words'] = len(re.findall(r'\b(\w+)\s+\1\b', text_lower))
    features['excessive_repeats'] = 1 if features['repeat_words'] > 2 else 0
    features['positive_words'] = sum(1 for w in text_lower.split() if w in ['love', 'amazing', 'perfect', 'best', 'excellent', 'awesome', 'great'])
    features['negative_words'] = sum(1 for w in text_lower.split() if w in ['worst', 'scam', 'terrible', 'waste', 'fake', 'fraud', 'broken'])
    features['sentiment_ratio'] = (features['positive_words'] + 1) / (features['negative_words'] + 1)
    features['brand_mentions'] = text_lower.count('amazon') + text_lower.count('flipkart') + text_lower.count('walmart')
    features['price_mentions'] = text_lower.count('price') + text_lower.count('cost') + text_lower.count('money')
    features['quality_mentions'] = text_lower.count('quality') + text_lower.count('value') + text_lower.count('worth')
    
    return features

# Test reviews
test_reviews = [
    # GENUINE REVIEWS (Should predict 0 - REAL)
    "I bought this product last week. Battery life is good, camera is average. Satisfied with the purchase.",
    "The delivery was on time and product works as expected. No complaints so far.",
    "Decent quality for the price. Not premium but does the job.",
    
    # FAKE REVIEWS (Should predict 1 - FAKE)
    "OMG!!!! This is the BEST PRODUCT EVER!!! I LOVE LOVE LOVE it!!! PERFECT!!! BUY NOW!!!",
    "WORST COMPANY!!! TOTAL SCAM!!! They stole my money!!! NEVER BUY FROM THEM!!!",
    "Amazing amazing amazing!!! So happy happy happy!!! Highly recommend!!!"
]

print("📝 Testing 6 reviews (3 Real, 3 Fake)")
print("-"*50)

correct = 0
for i, review in enumerate(test_reviews):
    # Extract features
    features = extract_advanced_features(review)
    features_df = pd.DataFrame([features])
    
    # Vectorize text
    text_vec = vectorizer.transform([review]).toarray()
    text_df = pd.DataFrame(text_vec, columns=[f'word_{i}' for i in range(text_vec.shape[1])])
    
    # Combine
    X = pd.concat([text_df, features_df.reset_index(drop=True)], axis=1)
    
    # Predict
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = max(proba) * 100
    
    # Show result
    result = "🚨 FAKE" if pred == 1 else "✅ REAL"
    
    # First 3 are Real (0), Last 3 are Fake (1)
    expected = 0 if i < 3 else 1
    is_correct = pred == expected
    
    if is_correct:
        correct += 1
        status = "✓ CORRECT"
    else:
        status = "✗ WRONG"
    
    print(f"\nReview {i+1}: {review[:60]}...")
    print(f"Prediction: {result} ({confidence:.1f}%) | {status}")

print("\n" + "="*50)
print(f"🎯 Accuracy: {correct}/{len(test_reviews)} = {correct/len(test_reviews)*100:.1f}%")
print("="*50)