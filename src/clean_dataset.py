import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/Iris.csv")

print("=" * 50)
print("ORIGINAL DATASET")
print("=" * 50)

print(df.head())

print("\nShape :", df.shape)

print("\nColumns")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())

# Remove Id column
df = df.drop("Id", axis=1)

# Rename columns
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

print("\n")
print("=" * 50)
print("CLEAN DATASET")
print("=" * 50)

print(df.head())

print("\nShape :", df.shape)

# Save cleaned dataset
df.to_csv(
    "dataset/iris_clean.csv",
    index=False
)

print("\nClean dataset saved successfully!")