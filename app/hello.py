from flask import Flask
app = Flask(__name__)

@app.route('/')
def home():
    return '<h1>✅ Flask is Working!</h1><p>Your PythonAnywhere setup is correct.</p>'

if __name__ == '__main__':
    app.run()
