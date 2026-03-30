# ============================================================
# model.py — House Price Prediction using Random Forest
# ============================================================

# WHY RANDOM FOREST INSTEAD OF LINEAR REGRESSION?
# ─────────────────────────────────────────────────
# Linear Regression assumes a STRAIGHT-LINE relationship between
# inputs and the target (price). House prices are NOT linear:
#   • A 5th bedroom adds less value than a 2nd bedroom (diminishing returns)
#   • Location interacts with size in complex, non-linear ways
#   • Outliers (luxury penthouses, derelict buildings) skew the fit badly
#
# Random Forest is an ENSEMBLE of many Decision Trees:
#   • Each tree learns different patterns from random subsets of data
#   • Trees are averaged → variance is reduced (no single over-fitted tree)
#   • Naturally captures NON-LINEAR relationships and FEATURE INTERACTIONS
#   • Robust to outliers — a bad data point only affects a few trees
#   • No need to scale/normalise features (unlike Linear Regression + regularisation)
#   • Gives feature_importances_ for free — we can explain what drives price
# ─────────────────────────────────────────────────

import numpy as np                          # numerical computing library
import pandas as pd                         # data manipulation in DataFrames
from sklearn.ensemble import RandomForestRegressor  # the core model we are using
from sklearn.model_selection import train_test_split  # splits data into train/test sets
from sklearn.metrics import (               # evaluation metrics
    mean_absolute_error,                    # average absolute error in $ terms
    mean_squared_error,                     # penalises large errors more
    r2_score                                # proportion of variance explained (0-1)
)
import joblib                               # saves/loads trained model to disk


# ── 1. SYNTHETIC DATASET ──────────────────────────────────────
# In production you would load a real CSV (e.g. Kaggle House Prices).
# Here we generate realistic-looking data so the project runs standalone.

np.random.seed(42)                          # fix random seed for reproducibility
N = 1000                                    # number of synthetic houses to generate

# Each feature is drawn from a plausible real-world distribution
area        = np.random.randint(500, 5000, N)        # sq ft: 500 – 5 000
bedrooms    = np.random.randint(1, 6, N)             # 1 – 5 bedrooms
bathrooms   = np.random.randint(1, 4, N)             # 1 – 3 bathrooms
location    = np.random.randint(1, 11, N)            # location rating 1 (poor) – 10 (prime)
age         = np.random.randint(0, 50, N)            # age of property in years
floors      = np.random.randint(1, 4, N)             # number of floors

# Non-linear price formula — mimics real-world complexity:
#   • area has diminishing returns  (sqrt)
#   • location has outsized influence (squared)
#   • older properties lose value    (negative age term)
price = (
    50 * np.sqrt(area)              # larger houses cost more, but not linearly
    + 15000 * bedrooms              # each bedroom adds a flat premium
    + 10000 * bathrooms             # each bathroom adds value
    + 8000  * location ** 1.5      # prime location premium grows super-linearly
    - 500   * age                  # depreciation per year
    + 5000  * floors               # multi-storey premium
    + np.random.normal(0, 10000, N) # Gaussian noise ≈ real-world uncertainty
)

# Assemble everything into a tidy DataFrame (table)
df = pd.DataFrame({
    'area':      area,
    'bedrooms':  bedrooms,
    'bathrooms': bathrooms,
    'location':  location,
    'age':       age,
    'floors':    floors,
    'price':     price
})

# Clip price to a sensible floor — no house costs less than $10 000
df['price'] = df['price'].clip(lower=10000)

print(f"[Data]  {len(df)} rows generated. Price range: "
      f"${df['price'].min():,.0f} – ${df['price'].max():,.0f}")


# ── 2. FEATURE / TARGET SPLIT ────────────────────────────────

FEATURE_COLS = ['area', 'bedrooms', 'bathrooms', 'location', 'age', 'floors']
# X holds the input features (what the model sees)
X = df[FEATURE_COLS].values    # shape: (N, 6)  — numpy array for sklearn

# y holds the target we want to predict (house price)
y = df['price'].values          # shape: (N,)


# ── 3. TRAIN / TEST SPLIT ────────────────────────────────────

# 80 % of data trains the model; 20 % is held out to measure real-world accuracy.
# random_state=42 ensures the same split every run (reproducibility).
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20 % goes to the test set
    random_state=42     # deterministic split
)
print(f"[Split] Train: {len(X_train)} | Test: {len(X_test)}")


# ── 4. MODEL DEFINITION ──────────────────────────────────────

# RandomForestRegressor hyper-parameters explained:
#   n_estimators  — number of trees in the forest; more = more stable, slower
#   max_depth     — max levels per tree; limits over-fitting
#   min_samples_split — a node only splits if it has this many samples; regularises
#   random_state  — seed for reproducibility
model = RandomForestRegressor(
    n_estimators=200,       # 200 trees — good balance of accuracy vs speed
    max_depth=15,           # trees are deep enough to capture complexity
    min_samples_split=5,    # prevents splits on tiny leaf groups
    n_jobs=-1,              # use ALL CPU cores in parallel
    random_state=42         # reproducible training
)


# ── 5. TRAINING ───────────────────────────────────────────────

print("[Train] Fitting Random Forest …")
model.fit(X_train, y_train)   # learn patterns from training data
print("[Train] Done.")


# ── 6. EVALUATION ────────────────────────────────────────────

y_pred = model.predict(X_test)          # generate predictions on unseen test data

mae  = mean_absolute_error(y_test, y_pred)   # avg absolute dollar error
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # root-mean-square error
r2   = r2_score(y_test, y_pred)              # 1.0 = perfect, 0.0 = baseline mean

print(f"\n[Eval]  MAE  : ${mae:>12,.0f}")    # average error in dollars
print(f"[Eval]  RMSE : ${rmse:>12,.0f}")    # error (penalises large mistakes)
print(f"[Eval]  R²   : {r2:.4f}")           # fraction of variance explained


# ── 7. FEATURE IMPORTANCE ────────────────────────────────────

# Random Forest tracks how much each feature reduces prediction error across trees.
# This gives us a ranking of which attributes matter most for price.
importances = model.feature_importances_   # array of shape (6,), sums to 1.0
print("\n[Importance] Feature weights:")
for name, imp in sorted(zip(FEATURE_COLS, importances),
                         key=lambda x: x[1], reverse=True):
    bar = "█" * int(imp * 40)              # simple ASCII bar chart
    print(f"  {name:<12} {imp:.4f}  {bar}")


# ── 8. SAVE MODEL ────────────────────────────────────────────

joblib.dump(model, 'house_model.pkl')   # serialise trained model to disk
# The Flask app will load 'house_model.pkl' at startup — no retraining needed.
print("\n[Save]  Model saved to house_model.pkl")


# ── 9. PREDICT FUNCTION (reused by Flask) ────────────────────

def predict_price(area, bedrooms, bathrooms, location, age, floors):
    """
    Given property attributes, return an estimated price.
    Accepts scalar Python values; converts to the 2-D array sklearn expects.
    """
    features = np.array([[area, bedrooms, bathrooms,
                          location, age, floors]], dtype=float)  # shape (1, 6)
    price_pred = model.predict(features)[0]   # predict returns an array; take index 0
    return max(price_pred, 10000)             # floor at $10 000 for sanity


# Quick smoke-test — a medium 3-bed house in a good location
sample_price = predict_price(
    area=1800, bedrooms=3, bathrooms=2,
    location=7, age=10, floors=2
)
print(f"\n[Test]  Sample prediction: ${sample_price:,.0f}")
