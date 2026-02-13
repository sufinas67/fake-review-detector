import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

# BERT IMPORTS
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    BERT_AVAILABLE = True
    print("✅ BERT libraries loaded")
except:
    print("⚠️ BERT not available")
    BERT_AVAILABLE = False

class AdvancedReviewDetector:
    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self.ensemble = None
        self.scaler = StandardScaler()
        self.bert_tokenizer = None
        self.bert_model = None
        self.feature_columns = None
        print("🚀 Advanced Detector Ready")
    
    def load_bert(self):
        if not BERT_AVAILABLE:
            return False
        try:
            print("📚 Loading BERT...")
            self.bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            self.bert_model = AutoModel.from_pretrained('bert-base-uncased')
            self.bert_model.eval()
            print("✅ BERT loaded")
            return True
        except:
            return False
    
    def get_bert_embeddings(self, texts):
        if self.bert_model is None:
            return None
        embeddings = []
        with torch.no_grad():
            for text in texts[:100]:  # Limit for speed
                inputs = self.bert_tokenizer(text, return_tensors="pt", truncation=True, max_length=64, padding='max_length')
                outputs = self.bert_model(**inputs)
                emb = outputs.last_hidden_state[:, 0, :].numpy()
                embeddings.append(emb[0][:20])  # Take first 20 dimensions
        return np.array(embeddings)
    
    def extract_features(self, df):
        features = pd.DataFrame()
        
        # Behavioral features
        features['account_age'] = df['account_age_days']
        features['new_account'] = (df['account_age_days'] < 30).astype(int)
        features['total_reviews'] = df['total_reviews']
        features['reviews_per_day'] = df['reviews_per_day']
        features['days_since_last'] = df['days_since_last_review']
        features['review_burst'] = (df['days_since_last_review'] < 2).astype(int)
        features['rating'] = df['rating']
        features['extreme_rating'] = ((df['rating'] == 1) | (df['rating'] == 5)).astype(int)
        features['verified'] = df['verified_purchase']
        features['helpful'] = df['helpful_votes']
        features['same_ip'] = df['same_ip_flag']
        
        # Text features
        features['length'] = df['review_length']
        features['word_count'] = df['word_count']
        features['exclamations'] = df['exclamation_count']
        features['questions'] = df['question_count']
        features['caps_ratio'] = df['caps_ratio']
        features['excessive_exclamations'] = (df['exclamation_count'] > 3).astype(int)
        
        return features
    
    def train(self, df):
        print("\n" + "="*50)
        print("🔬 TRAINING ADVANCED MODEL")
        print("="*50)
        
        # Extract features
        print("\n📊 Extracting features...")
        X = self.extract_features(df)
        print(f"   ✅ {len(X.columns)} features")
        
        # Add BERT features
        if self.load_bert():
            print("\n🤖 Adding BERT embeddings...")
            bert_emb = self.get_bert_embeddings(df['review_text'])
            if bert_emb is not None:
                bert_df = pd.DataFrame(bert_emb, columns=[f'bert_{i}' for i in range(bert_emb.shape[1])])
                X = pd.concat([X, bert_df], axis=1)
                print(f"   ✅ Added {bert_emb.shape[1]} BERT features")
        
        self.feature_columns = X.columns
        y = df['is_fake']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"\n✂️ Training: {len(X_train)} | Test: {len(X_test)}")
        
        # Scale
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        # Random Forest
        print("\n🌲 Training Random Forest...")
        self.rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        self.rf_model.fit(X_train, y_train)
        rf_acc = self.rf_model.score(X_test, y_test)
        print(f"   ✅ RF Accuracy: {rf_acc:.2%}")
        
        # XGBoost
        print("\n⚡ Training XGBoost...")
        self.xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        self.xgb_model.fit(X_train, y_train)
        xgb_acc = self.xgb_model.score(X_test, y_test)
        print(f"   ✅ XGB Accuracy: {xgb_acc:.2%}")
        
        # Ensemble
        print("\n🤝 Creating Ensemble...")
        from sklearn.ensemble import VotingClassifier
        self.ensemble = VotingClassifier([
            ('rf', self.rf_model),
            ('xgb', self.xgb_model)
        ], voting='soft')
        self.ensemble.fit(X_train, y_train)
        
        # Final evaluation
        y_pred = self.ensemble.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print("\n" + "="*50)
        print(f"🎯 FINAL ACCURACY: {accuracy:.2%}")
        print("="*50)
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fake']))
        
        return accuracy
    
    def save_model(self, path='models/advanced_ensemble.pkl'):
        model_data = {
            'ensemble': self.ensemble,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, path)
        print(f"\n💾 Model saved to: {path}")

# ============ RUN TRAINING ============
if __name__ == "__main__":
    print("="*50)
    print("🔥 ADVANCED FAKE REVIEW DETECTOR")
    print("="*50)
    
    # Load data
    print("\n📂 Loading dataset...")
    df = pd.read_csv('data/advanced_reviews_dataset.csv')
    print(f"   ✅ Loaded {len(df)} reviews")
    
    # Train
    detector = AdvancedReviewDetector()
    accuracy = detector.train(df)
    
    # Save
    detector.save_model()
    
    print("\n" + "="*50)
    print("✅ TRAINING COMPLETE!")
    print("="*50)