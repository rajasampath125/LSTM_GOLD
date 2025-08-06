import pandas as pd
import os

print("=== GOLD PRICE PREDICTION - SUBSTEP 1.1: BASIC INFO ===")
print("Checking project setup...")

# Check if we're in the right directory
current_dir = os.getcwd()
print(f"Current working directory: {current_dir}")

# Try to load the 4H data
try:
    print("\nAttempting to load 4H timeframe data...")
    df_4h = pd.read_csv('../data/XAUUSD_Candlestick_4_Hour_BID_02.07.2020-26.07.2025.csv')
    
    print("✅ SUCCESS: Data loaded successfully!")
    print(f"Dataset shape: {df_4h.shape[0]} rows, {df_4h.shape[1]} columns")
    print(f"Columns: {list(df_4h.columns)}")
    
except FileNotFoundError as e:
    print("❌ ERROR: Could not find the data file.")
    print("Please check that your CSV file is in the '../data/' folder")
    print(f"Error details: {e}")
    
except Exception as e:
    print(f"❌ ERROR: {e}")

print("\n=== SUBSTEP 1.1 COMPLETE ===")
