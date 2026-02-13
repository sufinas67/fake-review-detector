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

# BERT IMPORTS - FIXED
print("Loading BERT libraries...")
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    BERT_AVAILABLE = True
    print("✅ BERT libraries loaded successfully!")
except Exception as e:
    print(f"⚠️ BERT not available: {e}")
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
        """Load BERT model for embeddings"""
        if not BERT_AVAILABLE:
            print("⚠️ BERT libraries not available")
            return False
        
        try:
            print("📚 Downloading/Loading BERT model (this will take 1-2 minutes first time)...")
            self.bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            self.bert_model = AutoModel.from_pretrained('bert-base-uncased')
            self.bert_model.eval()
            print("✅ BERT model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading BERT: {e}")
            return False
    
    def get_bert_embeddings(self, texts):
        """Generate BERT embeddings for texts"""
        if self.bert_model is None:
            return None
        
        embeddings = []
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, min(len(texts), 100), batch_size):  # Limit to 100 for speed
                batch = texts[i:i+batch_size].tolist()
                inputs = self.bert_tokenizer(
                    batch, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=64, 
                    padding='max_length'
                )
                outputs = self.bert_model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
                embeddings.extend(batch_embeddings[:, :20])  # Take first 20 dimensions
        
        return np.array(embeddings)
    
    def extract_features(self, df):
        """Extract all features from dataframe"""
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
    
    def train(self, df, use_bert=True):
        """Train the ensemble model"""
        
        print("\n" + "="*60)
        print("🔬 TRAINING ADVANCED ENSEMBLE MODEL")
        print("="*60)
        
        # Extract features
        print("\n📊 Step 1: Extracting features...")
        X = self.extract_features(df)
        print(f"   ✅ Extracted {len(X.columns)} features")
        
        # Add BERT embeddings if requested
        if use_bert:
            print("\n🤖 Step 2: Adding BERT embeddings...")
            if self.load_bert():
                bert_emb = self.get_bert_embeddings(df['review_text'])
                if bert_emb is not None and len(bert_emb) > 0:
                    bert_df = pd.DataFrame(
                        bert_emb, 
                        columns=[f'bert_{i}' for i in range(bert_emb.shape[1])]
                    )
                    X = pd.concat([X, bert_df], axis=1)
                    print(f"   ✅ Added {bert_emb.shape[1]} BERT features")
                else:
                    print("   ⚠️ No BERT embeddings generated")
            else:
                print("   ⚠️ BERT not available, continuing without it")
        
        self.feature_columns = X.columns
        y = df['is_fake']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\n✂️ Step 3: Data split")
        print(f"   Training: {len(X_train)} reviews")
        print(f"   Testing: {len(X_test)} reviews")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        print("\n🌲 Step 4: Training Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X_train_scaled, y_train)
        rf_acc = self.rf_model.score(X_test_scaled, y_test)
        print(f"   ✅ Random Forest accuracy: {rf_acc:.2%}")
        
        # Train XGBoost
        print("\n⚡ Step 5: Training XGBoost...")
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.xgb_model.fit(X_train_scaled, y_train)
        xgb_acc = self.xgb_model.score(X_test_scaled, y_test)
        print(f"   ✅ XGBoost accuracy: {xgb_acc:.2%}")
        
        # Create Ensemble
        print("\n🤝 Step 6: Creating Ensemble...")
        from sklearn.ensemble import VotingClassifier
        self.ensemble = VotingClassifier(
            estimators=[
                ('rf', self.rf_model),
                ('xgb', self.xgb_model)
            ],
            voting='soft'
        )
        self.ensemble.fit(X_train_scaled, y_train)
        
        # Final Evaluation
        y_pred = self.ensemble.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print("\n" + "="*60)
        print(f"🎯 FINAL ENSEMBLE ACCURACY: {accuracy:.2%}")
        print("="*60)
        
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fake']))
        
        return accuracy
    
    def save_model(self, path='models/advanced_ensemble_model.pkl'):
        """Save the trained model"""
        model_data = {
            'ensemble': self.ensemble,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, path)
        print(f"\n💾 Model saved to: {path}")

# ============ MAIN TRAINING ============
if __name__ == "__main__":
    print("="*60)
    print("🔥 ADVANCED FAKE REVIEW DETECTOR WITH BERT")
    print("="*60)
    
    # Load dataset
    print("\n📂 Loading dataset...")
    df = pd.read_csv('data/advanced_reviews_dataset.csv')
    print(f"   ✅ Loaded {len(df)} reviews")
    print(f"   📊 Genuine: {len(df[df['is_fake']==0])}, Fake: {len(df[df['is_fake']==1])}")
    
    # Train with BERT
    detector = AdvancedReviewDetector()
    accuracy = detector.train(df, use_bert=True)
    
    # Save model
    detector.save_model()
    
    print("\n" + "="*60)
    print("✅ ADVANCED MODEL TRAINING COMPLETE!")
    print("="*60)