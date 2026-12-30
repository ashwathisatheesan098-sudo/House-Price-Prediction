
import numpy as np
import pandas as pd

# Load the training dataset
data = pd.read_csv("dataset/train.csv")

# Display first five rows
print("First five rows:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Display number of rows and columns
print("\nDataset Shape:")
print(data.shape)

# Display column names
print("\nColumn Names:")
print(data.columns.tolist())

# Display statistical summary
print("\nStatistical Summary:")
print(data.describe())
