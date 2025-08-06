import pandas as pd
import numpy as np

print("=== SUBSTEP 2.1: FEATURE ENGINEERING FOR LSTM ===")

# Load and prepare the clean dataset
df_4h = pd.read_csv('../data/XAUUSD_Candlestick_4_Hour_BID_02.07.2020-26.07.2025.csv')

# Convert datetime and filter to usable data (from Step 1.3)
df_4h['Local time'] = pd.to_datetime(df_4h['Local time'], 
                                    format='%d.%m.%Y %H:%M:%S.%f GMT%z',
                                    utc=True)
df_4h['Local time'] = pd.to_datetime(df_4h['Local time'])

# Filter to usable data (volume > 0)
df_clean = df_4h[df_4h['Volume'] > 0].copy()
df_clean = df_clean.reset_index(drop=True)

print(f"Working with {len(df_clean)} clean data points")
print(f"Creating features for LSTM training...")

print("\n2.1.1 BASIC PRICE FEATURES:")
# Basic OHLC features
df_clean['High_Low_Ratio'] = df_clean['High'] / df_clean['Low']
df_clean['Open_Close_Ratio'] = df_clean['Open'] / df_clean['Close']
df_clean['Price_Range'] = df_clean['High'] - df_clean['Low']
df_clean['Price_Range_Pct'] = (df_clean['Price_Range'] / df_clean['Close']) * 100

# Price position within range
df_clean['Close_Position'] = (df_clean['Close'] - df_clean['Low']) / df_clean['Price_Range']
df_clean['Close_Position'] = df_clean['Close_Position'].fillna(0.5)  # Handle division by zero

print("✅ Basic price features created:")
print("   - High/Low ratio, Open/Close ratio")
print("   - Price range (absolute & percentage)")
print("   - Close position within range")

print("\n2.1.2 MOVING AVERAGES (TREND FEATURES):")
# Moving averages for trend detection
periods = [5, 10, 20, 50]  # 20H, 40H, 80H, 200H (good for 4H data)

for period in periods:
    # Simple Moving Average
    df_clean[f'SMA_{period}'] = df_clean['Close'].rolling(window=period).mean()
    
    # Price relative to SMA (above/below trend)
    df_clean[f'Close_SMA_{period}_Ratio'] = df_clean['Close'] / df_clean[f'SMA_{period}']
    
    # SMA slope (trend direction)
    df_clean[f'SMA_{period}_Slope'] = df_clean[f'SMA_{period}'].diff()

print(f"✅ Moving averages created for periods: {periods}")
print("   - SMA values, Close/SMA ratios, SMA slopes")

print("\n2.1.3 TECHNICAL INDICATORS:")
# RSI (Relative Strength Index) - 14 period standard
def calculate_rsi(prices, window=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

df_clean['RSI_14'] = calculate_rsi(df_clean['Close'])
print("✅ RSI (14 period) calculated")

# MACD (Moving Average Convergence Divergence)
ema12 = df_clean['Close'].ewm(span=12).mean()
ema26 = df_clean['Close'].ewm(span=26).mean()
df_clean['MACD'] = ema12 - ema26
df_clean['MACD_Signal'] = df_clean['MACD'].ewm(span=9).mean()
df_clean['MACD_Histogram'] = df_clean['MACD'] - df_clean['MACD_Signal']
print("✅ MACD indicator calculated")

# Bollinger Bands
bb_period = 20
bb_std = 2
df_clean['BB_Middle'] = df_clean['Close'].rolling(window=bb_period).mean()
bb_rolling_std = df_clean['Close'].rolling(window=bb_period).std()
df_clean['BB_Upper'] = df_clean['BB_Middle'] + (bb_rolling_std * bb_std)
df_clean['BB_Lower'] = df_clean['BB_Middle'] - (bb_rolling_std * bb_std)
df_clean['BB_Position'] = (df_clean['Close'] - df_clean['BB_Lower']) / (df_clean['BB_Upper'] - df_clean['BB_Lower'])
print("✅ Bollinger Bands calculated")

print("\n2.1.4 VOLATILITY FEATURES:")
# Rolling volatility (important for direction prediction)
volatility_periods = [5, 10, 20]

for period in volatility_periods:
    df_clean[f'Volatility_{period}'] = df_clean['Close'].rolling(window=period).std()
    df_clean[f'Price_Change_{period}'] = df_clean['Close'].pct_change(periods=period) * 100

print(f"✅ Volatility features created for periods: {volatility_periods}")

print("\n2.1.5 DIRECTION TARGETS (WHAT WE WANT TO PREDICT):")
# Your multi-horizon prediction targets
horizons = [2, 4, 6, 12, 30]  # 8H, 16H, 1D, 3D, 5D
horizon_names = ['8H', '16H', '1D', '3D', '5D']

# FIXED: Use different variable name to avoid overwriting 'periods'
for horizon_period, name in zip(horizons, horizon_names):
    # Future price change
    future_close = df_clean['Close'].shift(-horizon_period)
    price_change = future_close - df_clean['Close']
    
    # Direction (0 = down, 1 = up)
    df_clean[f'Direction_{name}'] = (price_change > 0).astype(int)
    
    # Price change percentage
    df_clean[f'Price_Change_{name}'] = (price_change / df_clean['Close']) * 100

print(f"✅ Direction targets created for: {horizon_names}")

print("\n2.1.6 FEATURE SUMMARY:")
feature_columns = [col for col in df_clean.columns if col not in ['Local time', 'Open', 'High', 'Low', 'Close', 'Volume']]
target_columns = [col for col in df_clean.columns if col.startswith('Direction_')]

print(f"Total features created: {len(feature_columns)}")
print(f"Direction targets: {len(target_columns)}")
print(f"Non-null data points: {len(df_clean.dropna())}")

print("\nFeature categories:")
print(f"  - Basic price features: 6")
print(f"  - Moving averages: {len(periods) * 3}")  # FIXED: Now periods is still a list
print(f"  - Technical indicators: 7")
print(f"  - Volatility features: {len(volatility_periods) * 2}")
print(f"  - Direction targets: {len(target_columns)}")

# Save the engineered dataset
output_file = '../data/gold_4h_features_engineered.csv'
df_clean.to_csv(output_file, index=False)
print(f"\n💾 Engineered dataset saved to: {output_file}")

print("\n=== SUBSTEP 2.1 COMPLETE ===")
print("🎯 Features ready for LSTM training!")
