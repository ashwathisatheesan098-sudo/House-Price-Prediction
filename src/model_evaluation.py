
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load model comparison results
results = pd.read_csv("models/model_comparison.csv")

print("Model Performance:")
print(results.to_string(index=False))

# 1. RMSE Comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="RMSE"
)

plt.title("RMSE Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("RMSE")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("visualizations/rmse_comparison.png")
plt.show()


# 2. R2 Score Comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="R2"
)

plt.title("R2 Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("visualizations/r2_comparison.png")
plt.show()


# 3. Display the best model
best_model = results.sort_values(
    by="RMSE"
).iloc[0]

print("\nBest Performing Model:")
print(best_model)
