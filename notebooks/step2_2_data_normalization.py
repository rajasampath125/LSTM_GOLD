import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle

print("=== SUBSTEP 2.2: DATA NORMALIZATION FOR LSTM ===")

# Load the feature-engineered dataset
df_features = pd.read_csv('../data/gold_4h_features_engineered.csv')

print(f"Loaded {len(df_features)} rows with {df_features.shape[1]} columns")
print(f"Date range: {df_features['Local time'].iloc[0]} to {df_features['Local time'].iloc[-1]}")

print("\n2.2.1 DATA PREPARATION FOR NORMALIZATION:")

# Convert datetime column
df_features['Local time'] = pd.to_datetime(df_features['Local time'])

# Identify feature types
price_columns = ['Open', 'High', 'Low', 'Close']
volume_column = ['Volume']
target_columns = [col for col in df_features.columns if col.startswith('Direction_')]
feature_columns = [col for col in df_features.columns 
                  if col not in ['Local time'] + price_columns + volume_column + target_columns]

print(f"Original OHLC columns: {len(price_columns)}")
print(f"Volume column: {len(volume_column)}")
print(f"Feature columns: {len(feature_columns)}")
print(f"Direction target columns: {len(target_columns)}")

# Remove rows with NaN values (from rolling calculations)
df_clean = df_features.dropna().copy()
df_clean = df_clean.reset_index(drop=True)

print(f"\nAfter removing NaN values: {len(df_clean)} rows")
print(f"Data loss: {len(df_features) - len(df_clean)} rows ({(len(df_features) - len(df_clean))/len(df_features)*100:.1f}%)")

print("\n2.2.2 FEATURE SCALING STRATEGY:")
print("📋 Normalization plan:")
print("   - OHLC prices: MinMaxScaler (0-1 range)")
print("   - Volume: Log transformation + MinMaxScaler")
print("   - Technical features: StandardScaler (z-score)")
print("   - Direction targets: Keep as 0/1 (already binary)")

# Initialize scalers
price_scaler = MinMaxScaler(feature_range=(0, 1))
volume_scaler = MinMaxScaler(feature_range=(0, 1))
feature_scaler = StandardScaler()

print("\n2.2.3 SCALING OHLC PRICES:")
# Scale OHLC prices together to preserve relationships
price_data = df_clean[price_columns].values
scaled_prices = price_scaler.fit_transform(price_data)

# Create scaled price dataframe
df_scaled = df_clean[['Local time'] + target_columns].copy()
for i, col in enumerate(price_columns):
    df_scaled[f'{col}_scaled'] = scaled_prices[:, i]

print("✅ OHLC prices scaled to 0-1 range")
print(f"   Price range before: ${df_clean['Close'].min():.2f} - ${df_clean['Close'].max():.2f}")
print(f"   Price range after: {df_scaled['Close_scaled'].min():.3f} - {df_scaled['Close_scaled'].max():.3f}")

print("\n2.2.4 SCALING VOLUME:")
# Log transform volume to handle skewness, then scale
volume_data = df_clean['Volume'].values.reshape(-1, 1)
# Add small constant to avoid log(0)
volume_log = np.log1p(volume_data)  # log1p = log(1 + x)
scaled_volume = volume_scaler.fit_transform(volume_log)

df_scaled['Volume_scaled'] = scaled_volume.flatten()

print("✅ Volume log-transformed and scaled")
print(f"   Volume range before: {df_clean['Volume'].min():.0f} - {df_clean['Volume'].max():.0f}")
print(f"   Volume range after: {df_scaled['Volume_scaled'].min():.3f} - {df_scaled['Volume_scaled'].max():.3f}")

print("\n2.2.5 SCALING TECHNICAL FEATURES:")
# Scale all technical features
feature_data = df_clean[feature_columns].values
scaled_features = feature_scaler.fit_transform(feature_data)

# Add scaled features to dataframe
for i, col in enumerate(feature_columns):
    df_scaled[f'{col}_scaled'] = scaled_features[:, i]

print(f"✅ {len(feature_columns)} technical features standardized (z-score)")

# Check for any infinite or extremely large values
inf_count = np.isinf(scaled_features).sum()
large_count = (np.abs(scaled_features) > 10).sum()
print(f"   Infinite values: {inf_count}")
print(f"   Values > 10 std: {large_count}")

print("\n2.2.6 FINAL DATASET PREPARATION:")
# Create final column lists for training
scaled_price_cols = [f'{col}_scaled' for col in price_columns]
scaled_volume_cols = ['Volume_scaled']
scaled_feature_cols = [f'{col}_scaled' for col in feature_columns]

all_scaled_features = scaled_price_cols + scaled_volume_cols + scaled_feature_cols
total_features = len(all_scaled_features)

print(f"Total scaled features for LSTM: {total_features}")
print(f"  - Scaled OHLC: {len(scaled_price_cols)}")
print(f"  - Scaled Volume: {len(scaled_volume_cols)}")
print(f"  - Scaled Technical: {len(scaled_feature_cols)}")
print(f"  - Direction Targets: {len(target_columns)}")

# Verify data quality
print(f"\nData quality check:")
print(f"  Rows: {len(df_scaled)}")
print(f"  Features + targets: {len(all_scaled_features) + len(target_columns)}")
print(f"  NaN values: {df_scaled[all_scaled_features + target_columns].isnull().sum().sum()}")

print("\n2.2.7 SAVE NORMALIZED DATA AND SCALERS:")
# Save normalized dataset
output_file = '../data/gold_4h_normalized.csv'
df_scaled.to_csv(output_file, index=False)
print(f"💾 Normalized dataset saved to: {output_file}")

# Save scalers for future use (important for real-time predictions)
scalers = {
    'price_scaler': price_scaler,
    'volume_scaler': volume_scaler,
    'feature_scaler': feature_scaler,
    'price_columns': price_columns,
    'feature_columns': feature_columns,
    'all_scaled_features': all_scaled_features,
    'target_columns': target_columns
}

scaler_file = '../models/scalers.pkl'
with open(scaler_file, 'wb') as f:
    pickle.dump(scalers, f)
print(f"💾 Scalers saved to: {scaler_file}")

print(f"\n🎯 LSTM TRAINING DATA SUMMARY:")
print(f"✅ {len(df_scaled)} samples ready for training")
print(f"✅ {total_features} normalized input features")
print(f"✅ {len(target_columns)} direction prediction targets")
print(f"✅ Data range: 0-1 for prices, standardized for technical features")
print(f"✅ Scalers saved for production use")

print("\n=== SUBSTEP 2.2 COMPLETE ===")
print("🎯 Data perfectly normalized for LSTM training!")
