
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Load dataset
data = pd.read_csv("dataset/train.csv")

print("Original Dataset Shape:", data.shape)

# Separate target variable
X = data.drop("SalePrice", axis=1)
y = data["SalePrice"]

# Identify numerical and categorical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns

print("\nNumerical Columns:", len(numerical_columns))
print("Categorical Columns:", len(categorical_columns))

# Handle missing numerical values
numerical_imputer = SimpleImputer(strategy="median")

X[numerical_columns] = numerical_imputer.fit_transform(
    X[numerical_columns]
)

# Handle missing categorical values
categorical_imputer = SimpleImputer(
    strategy="most_frequent"
)

X[categorical_columns] = categorical_imputer.fit_transform(
    X[categorical_columns]
)

# Convert categorical features into numerical features
X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("\nProcessed Dataset Shape:", X.shape)

# Split dataset into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Validation Data Shape:", X_val.shape)

# Save processed datasets
X_train.to_csv("dataset/X_train.csv", index=False)
X_val.to_csv("dataset/X_val.csv", index=False)

y_train.to_csv("dataset/y_train.csv", index=False)
y_val.to_csv("dataset/y_val.csv", index=False)

print("\nData preprocessing completed successfully!")
