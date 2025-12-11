import pandas as pd

df = pd.read_csv(r"..\data\content.csv")

print("\n=== Columns in content.csv ===")
print(df.columns)

print("\n=== First 5 rows ===")
print(df.head())
