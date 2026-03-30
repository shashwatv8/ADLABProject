# ============================================================
# app.py — Flask Web Backend for House Price Prediction Portal
# ============================================================

from flask import Flask, request, jsonify, render_template_string  # core Flask components
import numpy as np           # needed to build the feature array for the model
import joblib                # loads the pre-trained Random Forest from disk
import os                    # for checking if model file exists

# ── CREATE FLASK APP ─────────────────────────────────────────
app = Flask(__name__)        # __name__ tells Flask where to find resources


# ── LOAD MODEL ───────────────────────────────────────────────
# We load the model ONCE at startup (not on every request) for performance.
# joblib.load() deserialises the RandomForestRegressor object back into memory.
MODEL_PATH = 'house_model.pkl'

if not os.path.exists(MODEL_PATH):
    # If model file is missing, train it now by importing model.py
    print("[App] Model file not found — running model.py to train …")
    import model              # executing model.py trains and saves house_model.pkl

# Load the saved Random Forest model from disk into the variable `rf_model`
rf_model = joblib.load(MODEL_PATH)
print(f"[App] Model loaded: {rf_model.n_estimators} trees, max_depth={rf_model.max_depth}")


# ── HTML TEMPLATE ─────────────────────────────────────────────
# Kept inline so the project is a single file; in production use templates/ folder.
HTML = open('index.html').read() if os.path.exists('index.html') else """
<!DOCTYPE html><html><body><h1>Please place index.html in the same folder.</h1></body></html>
"""


# ── ROUTE: HOME PAGE ─────────────────────────────────────────
@app.route('/')                      # maps HTTP GET / to this function
def index():
    return render_template_string(HTML)   # serve the HTML frontend


# ── ROUTE: PREDICTION API ─────────────────────────────────────
@app.route('/predict', methods=['POST'])   # only accepts POST requests (form data)
def predict():
    """
    Receives JSON with house attributes, returns predicted price as JSON.
    Called by the frontend's JavaScript fetch() when user clicks 'Predict'.
    """
    data = request.get_json()   # parse incoming JSON body into a Python dict

    # Extract each field; float() ensures the value is numeric (not a string)
    area      = float(data.get('area',      0))
    bedrooms  = float(data.get('bedrooms',  0))
    bathrooms = float(data.get('bathrooms', 0))
    location  = float(data.get('location',  5))
    age       = float(data.get('age',       0))
    floors    = float(data.get('floors',    1))

    # Build a 2-D numpy array with shape (1, 6) — sklearn always expects 2-D input
    features = np.array([[area, bedrooms, bathrooms, location, age, floors]])

    # Run inference — the Random Forest queries all 200 trees and averages results
    predicted_price = rf_model.predict(features)[0]   # [0] extracts the scalar

    # Apply a sensible floor — no prediction should be negative or near-zero
    predicted_price = max(predicted_price, 10000)

    # Return the result as JSON so JavaScript can read it
    return jsonify({
        'price': round(predicted_price, 2),    # rounded to cents
        'formatted': f"${predicted_price:,.0f}"  # human-readable string e.g. "$245,000"
    })


# ── ROUTE: FEATURE IMPORTANCE API ────────────────────────────
@app.route('/importance', methods=['GET'])    # GET request, no body needed
def importance():
    """
    Returns each feature's importance score from the Random Forest.
    The frontend uses this to draw the bar chart.
    """
    feature_names = ['area', 'bedrooms', 'bathrooms', 'location', 'age', 'floors']

    # feature_importances_ is a numpy array computed during training
    # It measures how much each feature reduces impurity (variance) across all trees
    scores = rf_model.feature_importances_.tolist()   # convert numpy → plain list for JSON

    # Zip names with scores into a list of dicts e.g. [{"feature":"area","score":0.42}, …]
    result = [{"feature": n, "score": round(s, 4)}
              for n, s in zip(feature_names, scores)]

    # Sort descending so the most important feature appears first
    result.sort(key=lambda x: x['score'], reverse=True)

    return jsonify(result)   # send as JSON


# ── ENTRY POINT ───────────────────────────────────────────────
if __name__ == '__main__':
    # debug=True → auto-reloads on code changes (development only!)
    # port=5000  → accessible at http://localhost:5000
    app.run(debug=True, port=5000)
