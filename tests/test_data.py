import pandas as pd

# Try to load the heart disease data
df = pd.read_csv('data/heart_disease.csv')
print("✅ Heart disease data loaded successfully!")
print(f"📊 Shape: {df.shape}")
print("\n📋 First 5 rows:")
print(df.head())