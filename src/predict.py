import joblib
import pandas as pd
import numpy as np

# Load model & feature names
model = joblib.load("model/vehicle_price_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

# Create empty input with all required features
input_data = pd.DataFrame(
    np.zeros((1, len(feature_names))),
    columns=feature_names
)

# -----------------------------
# Set values for known inputs
# -----------------------------
input_data.loc[0, "Car_Age"] = 3
input_data.loc[0, "km_driven"] = 40000
input_data.loc[0, "Horsepower"] = 300
input_data.loc[0, "Engine_Size"] = 3.0
input_data.loc[0, "Mileage"] = 12

# One-hot encoded values
if "Vehicle_Type_Luxury" in input_data.columns:
    input_data.loc[0, "Vehicle_Type_Luxury"] = 1

if "Fuel_Type_Petrol" in input_data.columns:
    input_data.loc[0, "Fuel_Type_Petrol"] = 1

if "Transmission_Automatic" in input_data.columns:
    input_data.loc[0, "Transmission_Automatic"] = 1

# -----------------------------
# Predict
# -----------------------------
predicted_price = model.predict(input_data)
print("Predicted Price:", predicted_price[0])
