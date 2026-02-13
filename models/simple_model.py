import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("="*50)
print("TRAINING FAKE REVIEW DETECTOR")
print("="*50)

# Load dataset
print("\n📂 Loading dataset...")
df = pd.read_csv('data/fake_reviews_dataset.csv')
print(f"   Loaded {len(df)} reviews")

# Create features
print("\n📊 Creating features...")
features = pd.DataFrame()

# Text features
features['review_length'] = df['review_text'].str.len()
features['exclamation_count'] = df['review_text'].str.count('!')
features['caps_ratio'] = df['review_text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1))

# Behavioral features
features['account_age_days'] = df['account_age_days']
features['total_reviews'] = df['total_reviews']
features['reviews_per_day'] = df['total_reviews'] / (df['account_age_days'] + 1)
features['verified_purchase'] = df['verified_purchase']
features['helpful_votes'] = df['helpful_votes']
features['rating'] = df['rating']

print(f"   Created {len(features.columns)} features")

# Split data
X = features
y = df['is_fake']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n✂️ Training set: {len(X_train)} reviews")
print(f"   Test set: {len(X_test)} reviews")

# Train model
print("\n🤖 Training Random Forest...")
model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
model.fit(X_train, y_train)
print("   ✅ Training complete!")

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Model Accuracy: {accuracy:.2%}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fake']))

# Feature importance
importance = pd.DataFrame({
    'feature': features.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔝 Top 5 Important Features:")
print(importance.head().to_string(index=False))

# Save model
joblib.dump(model, 'models/fake_review_detector.pkl')
print("\n💾 Model saved to: models/fake_review_detector.pkl")
print("\n" + "="*50)
print("✅ TRAINING COMPLETE!")
print("="*50)