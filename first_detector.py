# FIRST FAKE REVIEW DETECTOR - Baby Step Version
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# === STEP 1: Create tiny dataset (10 reviews) ===
print("📝 Creating dataset...")

data = {
    'review': [
        'This product is amazing! Best purchase ever! Buy buy buy!',
        'The item arrived broken. Very disappointed with quality.',
        'I LOVE this so much!!!!!! Perfect perfect perfect!!!',
        'Works as expected. Delivery was on time.',
        'Worst product ever. Scam. Do not waste your money.',
        'Great value for money. Would recommend to everyone.',
        'This is the best thing I ever bought!!! Must buy!!!',
        'Product stopped working after 2 days. Poor quality.',
        'Absolutely amazing! 5 stars! Perfect! Love it!',
        'Not worth the price. Cheap materials.'
    ],
    'label': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Fake, 0 = Real
}

df = pd.DataFrame(data)
print(f"✅ Created {len(df)} reviews\n")

# === STEP 2: Convert text to numbers ===
print("🔄 Converting text to numbers...")
vectorizer = TfidfVectorizer(max_features=100)
X = vectorizer.fit_transform(df['review']).toarray()
y = df['label']
print("✅ Text converted!\n")

# === STEP 3: Train model ===
print("🤖 Training model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)
print("✅ Model trained!\n")

# === STEP 4: Test accuracy ===
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"📊 Model Accuracy: {accuracy:.2f} ({accuracy*100:.0f}%)\n")

# === STEP 5: Test with new reviews ===
print("🧪 Testing with new reviews...")

new_reviews = [
    "I bought this product and it's okay. Does what it says.",
    "OMG!!! This is the BEST BEST BEST!!! You NEED to buy this NOW!!!",
]

for review in new_reviews:
    # Convert to numbers
    review_vector = vectorizer.transform([review])
    # Predict
    prediction = model.predict(review_vector)[0]
    # Show result
    result = "🚨 FAKE REVIEW" if prediction == 1 else "✅ GENUINE REVIEW"
    print(f"\nReview: {review}")
    print(f"Prediction: {result}")

print("\n✨ Done! This is your first fake review detector!")