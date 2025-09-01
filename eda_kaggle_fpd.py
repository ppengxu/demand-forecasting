import pandas as pd
import numpy as np

# Read the CSV file
df = pd.read_csv('data/kaggle_forecasts_for_product_demand.csv')

# Display basic information about the dataset
print("\n=== Basic Dataset Information ===")
print("\nDataset Shape:", df.shape)
print("\nColumns in the dataset:", df.columns.tolist())

print("\n=== Data Types of Columns ===")
print(df.dtypes)

print("\n=== Basic Statistics ===")
print(df.describe())

print("\n=== Unique Values Count for Each Column ===")
for column in df.columns:
    n_unique = df[column].nunique()
    print(f"\n{column}:")
    print(f"Number of unique values: {n_unique}")
    
    # If the number of unique values is less than 20, show them all
    if n_unique < 20:
        print("Unique values:")
        print(df[column].value_counts().head(20))
    else:
        print("Top 10 most frequent values:")
        print(df[column].value_counts().head(10))

print("\n=== Missing Values Analysis ===")
missing_values = df.isnull().sum()
print("\nMissing values count per column:")
print(missing_values)
print("\nMissing values percentage per column:")
print((missing_values / len(df)) * 100)
