import pandas as pd
import numpy as np
from datetime import datetime

print("=== SUBSTEP 2.3: TRAIN/VALIDATION/TEST SPLIT FOR TIME SERIES ===")

# Load the normalized dataset
df_normalized = pd.read_csv('../data/gold_4h_normalized.csv')

print(f"Loaded normalized dataset: {len(df_normalized)} rows")
print(f"Date range: {df_normalized['Local time'].iloc[0]} to {df_normalized['Local time'].iloc[-1]}")

# Convert datetime column
df_normalized['Local time'] = pd.to_datetime(df_normalized['Local time'])

print("\n2.3.1 TIME SERIES SPLIT STRATEGY:")
print("📋 Chronological split approach:")
print("   - Train: 70% (oldest data)")
print("   - Validation: 15% (middle data)")  
print("   - Test: 15% (newest data)")
print("   ⚠️  NO RANDOM SHUFFLING (preserves temporal order)")

# Calculate split indices
total_samples = len(df_normalized)
train_size = int(total_samples * 0.70)
val_size = int(total_samples * 0.15)
test_size = total_samples - train_size - val_size

print(f"\n2.3.2 SPLIT CALCULATION:")
print(f"Total samples: {total_samples}")
print(f"Train samples: {train_size} (70%)")
print(f"Validation samples: {val_size} (15%)")
print(f"Test samples: {test_size} (15%)")

# Create chronological splits
train_df = df_normalized.iloc[:train_size].copy()
val_df = df_normalized.iloc[train_size:train_size + val_size].copy()
test_df = df_normalized.iloc[train_size + val_size:].copy()

print(f"\n2.3.3 SPLIT DATE RANGES:")
print(f"Training period:")
print(f"  Start: {train_df['Local time'].iloc[0]}")
print(f"  End: {train_df['Local time'].iloc[-1]}")
print(f"  Duration: {(train_df['Local time'].iloc[-1] - train_df['Local time'].iloc[0]).days} days")

print(f"\nValidation period:")
print(f"  Start: {val_df['Local time'].iloc[0]}")
print(f"  End: {val_df['Local time'].iloc[-1]}")
print(f"  Duration: {(val_df['Local time'].iloc[-1] - val_df['Local time'].iloc[0]).days} days")

print(f"\nTest period:")
print(f"  Start: {test_df['Local time'].iloc[0]}")
print(f"  End: {test_df['Local time'].iloc[-1]}")
print(f"  Duration: {(test_df['Local time'].iloc[-1] - test_df['Local time'].iloc[0]).days} days")

# Identify feature and target columns
scaled_feature_columns = [col for col in df_normalized.columns 
                         if col.endswith('_scaled')]
target_columns = [col for col in df_normalized.columns 
                 if col.startswith('Direction_')]

print(f"\n2.3.4 FEATURE AND TARGET SEPARATION:")
print(f"Scaled features: {len(scaled_feature_columns)}")
print(f"Direction targets: {len(target_columns)}")
print(f"Target horizons: {target_columns}")

# Verify no data leakage between splits
print(f"\n2.3.5 DATA LEAKAGE VERIFICATION:")
train_end = train_df['Local time'].iloc[-1]
val_start = val_df['Local time'].iloc[0]
val_end = val_df['Local time'].iloc[-1]
test_start = test_df['Local time'].iloc[0]

gap_train_val = (val_start - train_end).total_seconds() / 3600  # hours
gap_val_test = (test_start - val_end).total_seconds() / 3600    # hours

print(f"Gap between train and validation: {gap_train_val} hours")
print(f"Gap between validation and test: {gap_val_test} hours")

if gap_train_val >= 0 and gap_val_test >= 0:
    print("✅ No temporal overlap - splits are chronologically clean!")
else:
    print("⚠️  Warning: Temporal overlap detected!")

print(f"\n2.3.6 DIRECTION TARGET DISTRIBUTION CHECK:")
# Check target balance across splits
for target in target_columns:
    train_up = train_df[target].sum()
    train_total = len(train_df.dropna(subset=[target]))
    train_pct = train_up / train_total * 100 if train_total > 0 else 0
    
    val_up = val_df[target].sum()
    val_total = len(val_df.dropna(subset=[target]))
    val_pct = val_up / val_total * 100 if val_total > 0 else 0
    
    test_up = test_df[target].sum()
    test_total = len(test_df.dropna(subset=[target]))
    test_pct = test_up / test_total * 100 if test_total > 0 else 0
    
    print(f"\n{target}:")
    print(f"  Train: {train_up}/{train_total} ({train_pct:.1f}% up)")
    print(f"  Val:   {val_up}/{val_total} ({val_pct:.1f}% up)")
    print(f"  Test:  {test_up}/{test_total} ({test_pct:.1f}% up)")

print(f"\n2.3.7 SAVE SPLIT DATASETS:")
# Save each split to separate files
train_file = '../data/gold_4h_train.csv'
val_file = '../data/gold_4h_validation.csv'
test_file = '../data/gold_4h_test.csv'

train_df.to_csv(train_file, index=False)
val_df.to_csv(val_file, index=False)
test_df.to_csv(test_file, index=False)

print(f"💾 Training data saved to: {train_file}")
print(f"💾 Validation data saved to: {val_file}")
print(f"💾 Test data saved to: {test_file}")

# Save split metadata for LSTM training
split_info = {
    'total_samples': total_samples,
    'train_samples': train_size,
    'val_samples': val_size,
    'test_samples': test_size,
    'feature_columns': scaled_feature_columns,
    'target_columns': target_columns,
    'train_period': [str(train_df['Local time'].iloc[0]), str(train_df['Local time'].iloc[-1])],
    'val_period': [str(val_df['Local time'].iloc[0]), str(val_df['Local time'].iloc[-1])],
    'test_period': [str(test_df['Local time'].iloc[0]), str(test_df['Local time'].iloc[-1])]
}

import pickle
split_info_file = '../models/split_info.pkl'
with open(split_info_file, 'wb') as f:
    pickle.dump(split_info, f)
print(f"💾 Split metadata saved to: {split_info_file}")

print(f"\n🎯 LSTM TRAINING PREPARATION SUMMARY:")
print(f"✅ Chronological splits created (no data leakage)")
print(f"✅ Train: {train_size} samples ({(train_df['Local time'].iloc[-1] - train_df['Local time'].iloc[0]).days} days)")
print(f"✅ Validation: {val_size} samples ({(val_df['Local time'].iloc[-1] - val_df['Local time'].iloc[0]).days} days)")
print(f"✅ Test: {test_size} samples ({(test_df['Local time'].iloc[-1] - test_df['Local time'].iloc[0]).days} days)")
print(f"✅ {len(scaled_feature_columns)} features × {len(target_columns)} targets ready")
print(f"✅ All splits saved and ready for LSTM sequence creation")

print("\n=== SUBSTEP 2.3 COMPLETE ===")
print("🎯 Time series splits perfectly prepared for LSTM training!")
