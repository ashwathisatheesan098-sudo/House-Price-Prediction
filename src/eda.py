
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/train.csv")

# Display basic information
print("Dataset Shape:", data.shape)

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Information:")
data.info()

print("\nStatistical Summary:")
print(data.describe())



# Check missing values
missing_values = data.isnull().sum()

# Display columns containing missing values
missing_values = missing_values[missing_values > 0]

# Sort in descending order
missing_values = missing_values.sort_values(ascending=False)

print("\nMissing Values:")
print(missing_values)



plt.figure(figsize=(10, 5))

sns.histplot(data["SalePrice"], kde=True)

plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Frequency")

plt.savefig("visualizations/house_price_distribution.png")
plt.show()



plt.figure(figsize=(10, 5))

sns.scatterplot(
    x="GrLivArea",
    y="SalePrice",
    data=data
)

plt.title("Living Area vs House Price")
plt.xlabel("Living Area (Square Feet)")
plt.ylabel("Sale Price")

plt.savefig("visualizations/area_vs_price.png")
plt.show()



# Select numerical columns
numeric_data = data.select_dtypes(include=[np.number])

# Calculate correlation
correlation = numeric_data.corr()

# Plot heatmap
plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Correlation Heatmap")

plt.savefig("visualizations/correlation_heatmap.png")
plt.show()

# Display features most correlated with SalePrice
print("\nTop Features Related to SalePrice:")

print(
    correlation["SalePrice"]
    .sort_values(ascending=False)
    .head(10)
)
