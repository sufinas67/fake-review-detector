import streamlit as st
import joblib
import pandas as pd
import numpy as np
import re

# Load the trained model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load('fake_review_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

# Feature extraction function (same as before)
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

# Page config
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🔍",
    layout="centered"
)

# Title
st.title("🔍 Fake Review Detector")
st.markdown("---")

# Load model
try:
    model, vectorizer = load_model()
    st.success("✅ Model loaded successfully!")
except:
    st.error("❌ Model not found. Please train the model first.")
    st.stop()

# Input section
st.subheader("📝 Enter Review Text")
review_text = st.text_area("Paste the review here:", height=150)

col1, col2, col3 = st.columns([1,1,1])
with col2:
    analyze_btn = st.button("🔍 Analyze Review", type="primary", use_container_width=True)

st.markdown("---")

# Analysis
if analyze_btn and review_text:
    with st.spinner("Analyzing review..."):
        # Extract features
        features = extract_advanced_features(review_text)
        features_df = pd.DataFrame([features])
        
        # Vectorize text
        text_vec = vectorizer.transform([review_text]).toarray()
        text_df = pd.DataFrame(text_vec, columns=[f'word_{i}' for i in range(text_vec.shape[1])])
        
        # Combine features
        X = pd.concat([text_df, features_df.reset_index(drop=True)], axis=1)
        
        # Predict
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0]
        confidence = max(probability) * 100
        
        # Display result
        st.markdown("### 📊 Analysis Result")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("🚨 **FAKE REVIEW DETECTED**")
                st.metric("Confidence", f"{confidence:.1f}%")
            else:
                st.success("✅ **GENUINE REVIEW**")
                st.metric("Confidence", f"{confidence:.1f}%")
        
        with col2:
            # Show probability distribution
            proba_df = pd.DataFrame({
                'Type': ['Real', 'Fake'],
                'Probability': probability
            })
            st.bar_chart(proba_df.set_index('Type'))
        
        # Show suspicious features
        st.markdown("### 🔍 Suspicious Patterns Detected")
        
        suspicious = []
        if features['exclamation_count'] > 3:
            suspicious.append(f"• Too many exclamation marks: {features['exclamation_count']}!")
        if features['all_caps_words'] > 0:
            suspicious.append(f"• ALL CAPS words: {features['all_caps_words']}")
        if features['repeat_words'] > 1:
            suspicious.append(f"• Repeated words: {features['repeat_words']}")
        if features['positive_words'] > 5:
            suspicious.append(f"• Too many positive words: {features['positive_words']}")
        if features['negative_words'] > 5:
            suspicious.append(f"• Too many negative words: {features['negative_words']}")
        
        if suspicious:
            for item in suspicious:
                st.write(item)
        else:
            st.write("✓ No suspicious patterns detected")
        
        # Review stats
        st.markdown("### 📈 Review Statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Words", features['word_count'])
        col2.metric("Characters", features['length'])
        col3.metric("Exclamations", features['exclamation_count'])
        col4.metric("ALL CAPS", features['all_caps_words'])

elif analyze_btn and not review_text:
    st.warning("⚠️ Please enter a review to analyze.")

# Footer
st.markdown("---")
st.markdown("### 📋 Example Reviews")
st.markdown("Click on any example to test:")

col1, col2 = st.columns(2)

with col1:
    if st.button("📝 Example 1 - Genuine"):
        st.session_state.example = "I bought this phone last week. Battery life is good, camera quality is average for the price. Overall satisfied with the product."
        st.rerun()
    
    if st.button("📝 Example 2 - Genuine"):
        st.session_state.example = "The delivery was prompt and the product was well packaged. It works as expected. No complaints."
        
with col2:
    if st.button("🚨 Example 3 - Fake"):
        st.session_state.example = "OMG!!!! This is the BEST PRODUCT EVER!!! I ABSOLUTELY LOVE IT!!! PERFECT PERFECT PERFECT!!! BUY BUY BUY!!!"
    
    if st.button("🚨 Example 4 - Fake"):
        st.session_state.example = "WORST COMPANY EVER!!! COMPLETE SCAM!!! They stole my money!!! NEVER BUY FROM THEM!!! TERRIBLE!!!"

# Auto-fill example if selected
if 'example' in st.session_state:
    st.text_area("Selected Review:", st.session_state.example, height=100, key="example_display")
