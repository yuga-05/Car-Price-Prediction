import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# -----------------------------
# Load processed data
# -----------------------------
df = pd.read_csv("data/processed_vehicle_data.csv")

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save feature names
feature_names = X.columns
joblib.dump(feature_names, "model/feature_names.pkl")
print("Feature names saved")

# -----------------------------
# 1. Linear Regression
# -----------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

# -----------------------------
# 2. Random Forest
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# -----------------------------
# Evaluation function
# -----------------------------
def evaluate(model_name, y_true, y_pred):
    print(f"\n{model_name} Performance")
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2 Score:", r2_score(y_true, y_pred))

# -----------------------------
# Results
# -----------------------------
evaluate("Linear Regression", y_test, lr_preds)
evaluate("Random Forest", y_test, rf_preds)

import joblib

joblib.dump(rf, "model/vehicle_price_model.pkl")
print("Model saved as model/vehicle_price_model.pkl")
