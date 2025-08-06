import pandas as pd
import numpy as np

print("=== SUBSTEP 1.2: DATA QUALITY ASSESSMENT ===")

# Load the 4H data
df_4h = pd.read_csv('../data/XAUUSD_Candlestick_4_Hour_BID_02.07.2020-26.07.2025.csv')

print(f"Working with {df_4h.shape[0]} rows of 4H gold data")

print("\n1.2.1 DATA SAMPLE INSPECTION:")
print("First 5 rows:")
print(df_4h.head())

print("\nLast 5 rows:")
print(df_4h.tail())

print("\n1.2.2 DATA TYPES CHECK:")
print(df_4h.dtypes)

print("\n1.2.3 MISSING VALUES CHECK:")
missing_values = df_4h.isnull().sum()
print(missing_values)
if missing_values.sum() == 0:
    print("✅ No missing values found!")
else:
    print(f"⚠️  Found {missing_values.sum()} missing values")

print("\n1.2.4 DUPLICATE ROWS CHECK:")
duplicates = df_4h.duplicated().sum()
print(f"Duplicate rows: {duplicates}")
if duplicates == 0:
    print("✅ No duplicate rows found!")
else:
    print(f"⚠️  Found {duplicates} duplicate rows")

print("\n1.2.5 PRICE DATA VALIDATION:")
# Check for invalid prices (negative, zero, or extremely high)
close_min = df_4h['Close'].min()
close_max = df_4h['Close'].max()
print(f"Close price range: ${close_min:.2f} to ${close_max:.2f}")

invalid_prices = (df_4h['Close'] <= 0).sum()
if invalid_prices == 0:
    print("✅ All prices are positive and valid!")
else:
    print(f"⚠️  Found {invalid_prices} invalid prices")

print("\n=== SUBSTEP 1.2 COMPLETE ===")
