from flask import Flask
import joblib
import os
import sys

app = Flask(__name__)

print("="*50, file=sys.stderr)
print("MODEL TEST APP STARTING", file=sys.stderr)
print("="*50, file=sys.stderr)

# Test model loading
model_path = '/home/sufinas67/fake-review-detector/models/simple_model.pkl'
print(f"Looking for model at: {model_path}", file=sys.stderr)

if os.path.exists(model_path):
    print(f"✅ Model file found! Size: {os.path.getsize(model_path)} bytes", file=sys.stderr)
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded successfully!", file=sys.stderr)
        print(f"Model type: {type(model)}", file=sys.stderr)
    except Exception as e:
        print(f"❌ Error loading model: {e}", file=sys.stderr)
        model = None
else:
    print(f"❌ Model file NOT found!", file=sys.stderr)
    model = None

@app.route('/')
def home():
    if model is not None:
        return '<h1>✅ Model Loaded Successfully!</h1><p>The ML model is ready to use.</p>'
    else:
        return '<h1>❌ Model Not Loaded</h1><p>Check the error log for details.</p>'

@app.route('/status')
def status():
    return f"Model loaded: {model is not None}"
