import pandas as pd
import numpy as np

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/combined_vehicle_data.csv")

print("Initial shape:", df.shape)

# -----------------------------
# 1. Fix target column
# -----------------------------
if "selling_price" in df.columns:
    df.rename(columns={"selling_price": "Selling_Price"}, inplace=True)

# Drop duplicate price column if exists
df = df.loc[:, ~df.columns.duplicated()]

# -----------------------------
# 2. Select important features only
# -----------------------------
selected_features = [
    "Selling_Price",
    "Vehicle_Type",
    "Year",
    "km_driven",
    "Horsepower",
    "Engine_Size",
    "Mileage",
    "Fuel_Type",
    "Transmission",
    "Owner"
]

existing_features = [col for col in selected_features if col in df.columns]
df = df[existing_features]

print("After feature selection:", df.shape)

# -----------------------------
# 3. Handle missing values smartly
# -----------------------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

# -----------------------------
# 4. Feature engineering
# -----------------------------
CURRENT_YEAR = 2025
if "Year" in df.columns:
    df["Car_Age"] = CURRENT_YEAR - df["Year"]
    df.drop(columns=["Year"], inplace=True)

# -----------------------------
# 5. Encode categorical variables
# -----------------------------
df_encoded = pd.get_dummies(df, drop_first=True)

print("Final dataset shape:", df_encoded.shape)

# -----------------------------
# Save final dataset
# -----------------------------
df_encoded.to_csv("data/processed_vehicle_data.csv", index=False)
print("Saved as data/processed_vehicle_data.csv")
