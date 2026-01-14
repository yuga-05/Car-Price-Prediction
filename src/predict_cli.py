import joblib
import pandas as pd
import numpy as np

# -----------------------------
# Load model & feature schema
# -----------------------------
model = joblib.load("model/vehicle_price_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

print("\n🚗 Vehicle Price Prediction (Terminal Based)")
print("-" * 45)

# -----------------------------
# Take user input
# -----------------------------
vehicle_type = input("Vehicle Type (Regular / Luxury / Race): ").strip().title()
car_age = int(input("Car Age (years): "))
km_driven = int(input("Kilometers Driven: "))
horsepower = float(input("Horsepower: "))
engine_size = float(input("Engine Size (Liters): "))
mileage = float(input("Mileage (km/l): "))
fuel_type = input("Fuel Type (Petrol / Diesel / Electric): ").strip().title()
transmission = input("Transmission (Manual / Automatic): ").strip().title()

# -----------------------------
# Create empty input frame
# -----------------------------
input_df = pd.DataFrame(
    np.zeros((1, len(feature_names))),
    columns=feature_names
)

# -----------------------------
# Fill numerical values
# -----------------------------
if "Car_Age" in input_df.columns:
    input_df.loc[0, "Car_Age"] = car_age

if "km_driven" in input_df.columns:
    input_df.loc[0, "km_driven"] = km_driven

if "Horsepower" in input_df.columns:
    input_df.loc[0, "Horsepower"] = horsepower

if "Engine_Size" in input_df.columns:
    input_df.loc[0, "Engine_Size"] = engine_size

if "Mileage" in input_df.columns:
    input_df.loc[0, "Mileage"] = mileage

# -----------------------------
# Handle categorical inputs
# -----------------------------
vehicle_col = f"Vehicle_Type_{vehicle_type}"
fuel_col = f"Fuel_Type_{fuel_type}"
trans_col = f"Transmission_{transmission}"

if vehicle_col in input_df.columns:
    input_df.loc[0, vehicle_col] = 1

if fuel_col in input_df.columns:
    input_df.loc[0, fuel_col] = 1

if trans_col in input_df.columns:
    input_df.loc[0, trans_col] = 1

# -----------------------------
# Predict
# -----------------------------
predicted_price = model.predict(input_df)[0]

print("\nPrediction Result")
print("-" * 25)
print(f"Estimated Vehicle Price: ₹ {predicted_price:,.2f}")
print("-" * 25)
