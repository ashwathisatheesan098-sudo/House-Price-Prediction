
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# Load original dataset
data = pd.read_csv("dataset/train.csv")

X = data.drop(["SalePrice", "Id"], axis=1)
y = data["SalePrice"]

# Split dataset using the same random state
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Load trained model
model = joblib.load("models/best_model.pkl")

# Generate predictions
predictions = model.predict(X_val)

# Compare actual and predicted prices
comparison = pd.DataFrame({
    "Actual Price": y_val.values,
    "Predicted Price": predictions
})

print(comparison.head(10))

# Create scatter plot
plt.figure(figsize=(8, 6))

sns.scatterplot(
    x="Actual Price",
    y="Predicted Price",
    data=comparison
)

# Ideal prediction line
minimum = min(y_val.min(), predictions.min())
maximum = max(y_val.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.tight_layout()
plt.savefig("visualizations/actual_vs_predicted.png")
plt.show()
