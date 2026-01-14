import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load datasets
# -----------------------------
regular = pd.read_csv("data/regular_cars.csv")
luxury = pd.read_csv("data/luxury_cars.csv")
race = pd.read_csv("data/race_cars.csv")

# Add Vehicle_Type column
regular["Vehicle_Type"] = "Regular"
luxury["Vehicle_Type"] = "Luxury"
race["Vehicle_Type"] = "Race"

# Standardize price column
if "Price" in luxury.columns:
    luxury.rename(columns={"Price": "Selling_Price"}, inplace=True)

if "Price" in race.columns:
    race.rename(columns={"Price": "Selling_Price"}, inplace=True)

# Combine datasets
df = pd.concat([regular, luxury, race], ignore_index=True, sort=False)

print("Combined shape:", df.shape)
print(df["Vehicle_Type"].value_counts())

# -----------------------------
# 1. Price distribution
# -----------------------------
plt.figure()
sns.histplot(df["Selling_Price"], bins=50, kde=True)
plt.title("Overall Price Distribution")
plt.show()

# -----------------------------
# 2. Price by Vehicle Type
# -----------------------------
plt.figure()
sns.boxplot(x="Vehicle_Type", y="Selling_Price", data=df)
plt.title("Price Comparison by Vehicle Type")
plt.show()

# -----------------------------
# 3. Horsepower vs Price (if available)
# -----------------------------
if "Horsepower" in df.columns:
    plt.figure()
    sns.scatterplot(
        x="Horsepower",
        y="Selling_Price",
        hue="Vehicle_Type",
        data=df
    )
    plt.title("Horsepower vs Selling Price")
    plt.show()

# -----------------------------
# 4. Missing values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Save combined dataset
# -----------------------------
df.to_csv("data/combined_vehicle_data.csv", index=False)
print("✅ Combined dataset saved as data/combined_vehicle_data.csv")
