import pandas as pd
import numpy as np
import pickle

print("=== SUBSTEP 2.4: LSTM SEQUENCE CREATION ===")

# Load split datasets
train_df = pd.read_csv('../data/gold_4h_train.csv')
val_df = pd.read_csv('../data/gold_4h_validation.csv')
test_df = pd.read_csv('../data/gold_4h_test.csv')

print(f"Loaded datasets:")
print(f"  Train: {len(train_df)} samples")
print(f"  Validation: {len(val_df)} samples")
print(f"  Test: {len(test_df)} samples")

# Load split metadata
with open('../models/split_info.pkl', 'rb') as f:
    split_info = pickle.load(f)

feature_columns = split_info['feature_columns']
target_columns = split_info['target_columns']

print(f"\nFeatures: {len(feature_columns)}")
print(f"Targets: {len(target_columns)}")
print(f"Target horizons: {target_columns}")

print("\n2.4.1 SEQUENCE CREATION STRATEGY:")
print("📋 LSTM sequence approach:")
print("   - Sequence length: 60 periods (10 days of 4H data)")
print("   - Input: 60 timesteps × 41 features")
print("   - Output: 5 direction predictions (8H, 16H, 1D, 3D, 5D)")
print("   - Sliding window: Create overlapping sequences")

# Define sequence parameters
SEQUENCE_LENGTH = 60  # 10 days of 4H data for pattern recognition
PREDICTION_HORIZONS = [2, 4, 6, 12, 30]  # Corresponding to your direction targets

print(f"\n2.4.2 SEQUENCE CREATION FUNCTION:")

def create_lstm_sequences(df, sequence_length, feature_cols, target_cols):
    """
    Create LSTM sequences from time series data
    """
    # Convert to numpy arrays for faster processing
    features = df[feature_cols].values
    
    # Initialize lists to store sequences
    X_sequences = []
    y_sequences = {target: [] for target in target_cols}
    
    # Create sequences using sliding window
    for i in range(sequence_length, len(df)):
        # Input sequence: previous 60 timesteps
        X_seq = features[i-sequence_length:i]
        X_sequences.append(X_seq)
        
        # Output targets: direction predictions at different horizons
        for target in target_cols:
            if pd.notna(df.iloc[i][target]):  # Check if target is available
                y_sequences[target].append(int(df.iloc[i][target]))
            else:
                y_sequences[target].append(np.nan)
    
    # Convert to numpy arrays
    X = np.array(X_sequences)
    y_dict = {}
    for target in target_cols:
        y_dict[target] = np.array(y_sequences[target])
    
    return X, y_dict

print("✅ Sequence creation function defined")

print("\n2.4.3 CREATE TRAINING SEQUENCES:")
print("Processing training data...")

X_train, y_train_dict = create_lstm_sequences(
    train_df, SEQUENCE_LENGTH, feature_columns, target_columns
)

print(f"Training sequences created:")
print(f"  Input shape: {X_train.shape}")
print(f"  Samples: {X_train.shape[0]}")
print(f"  Timesteps: {X_train.shape[1]}")
print(f"  Features: {X_train.shape[2]}")

for target in target_columns:
    valid_targets = ~np.isnan(y_train_dict[target])
    valid_count = np.sum(valid_targets)
    if valid_count > 0:
        up_count = np.sum(y_train_dict[target][valid_targets])
        up_pct = up_count / valid_count * 100
        print(f"  {target}: {valid_count} valid samples ({up_pct:.1f}% up)")

print("\n2.4.4 CREATE VALIDATION SEQUENCES:")
print("Processing validation data...")

X_val, y_val_dict = create_lstm_sequences(
    val_df, SEQUENCE_LENGTH, feature_columns, target_columns
)

print(f"Validation sequences created:")
print(f"  Input shape: {X_val.shape}")

for target in target_columns:
    valid_targets = ~np.isnan(y_val_dict[target])
    valid_count = np.sum(valid_targets)
    if valid_count > 0:
        up_count = np.sum(y_val_dict[target][valid_targets])
        up_pct = up_count / valid_count * 100
        print(f"  {target}: {valid_count} valid samples ({up_pct:.1f}% up)")

print("\n2.4.5 CREATE TEST SEQUENCES:")
print("Processing test data...")

X_test, y_test_dict = create_lstm_sequences(
    test_df, SEQUENCE_LENGTH, feature_columns, target_columns
)

print(f"Test sequences created:")
print(f"  Input shape: {X_test.shape}")

for target in target_columns:
    valid_targets = ~np.isnan(y_test_dict[target])
    valid_count = np.sum(valid_targets)
    if valid_count > 0:
        up_count = np.sum(y_test_dict[target][valid_targets])
        up_pct = up_count / valid_count * 100
        print(f"  {target}: {valid_count} valid samples ({up_pct:.1f}% up)")

print("\n2.4.6 DATA QUALITY VERIFICATION:")
# Check for any issues with the sequences
print("Verifying sequence quality...")

# Check for NaN values in input sequences
nan_count_train = np.isnan(X_train).sum()
nan_count_val = np.isnan(X_val).sum()
nan_count_test = np.isnan(X_test).sum()

print(f"NaN values in input sequences:")
print(f"  Train: {nan_count_train}")
print(f"  Validation: {nan_count_val}")
print(f"  Test: {nan_count_test}")

# Check sequence value ranges
print(f"\nInput sequence value ranges:")
print(f"  Train - Min: {X_train.min():.3f}, Max: {X_train.max():.3f}")
print(f"  Val - Min: {X_val.min():.3f}, Max: {X_val.max():.3f}")
print(f"  Test - Min: {X_test.min():.3f}, Max: {X_test.max():.3f}")

if nan_count_train == 0 and nan_count_val == 0 and nan_count_test == 0:
    print("✅ All input sequences are clean (no NaN values)")
else:
    print("⚠️  Warning: NaN values found in input sequences")

print("\n2.4.7 SAVE LSTM-READY SEQUENCES:")
# Save sequences for model training
sequences_data = {
    'X_train': X_train,
    'X_val': X_val,
    'X_test': X_test,
    'y_train_dict': y_train_dict,
    'y_val_dict': y_val_dict,
    'y_test_dict': y_test_dict,
    'sequence_length': SEQUENCE_LENGTH,
    'feature_columns': feature_columns,
    'target_columns': target_columns,
    'prediction_horizons': PREDICTION_HORIZONS
}

sequences_file = '../data/lstm_sequences.pkl'
with open(sequences_file, 'wb') as f:
    pickle.dump(sequences_data, f)
print(f"💾 LSTM sequences saved to: {sequences_file}")

# Save summary information
sequence_summary = {
    'train_samples': X_train.shape[0],
    'val_samples': X_val.shape[0],
    'test_samples': X_test.shape[0],
    'sequence_length': SEQUENCE_LENGTH,
    'n_features': X_train.shape[2],
    'n_targets': len(target_columns),
    'input_shape': X_train.shape,
    'ready_for_training': True
}

summary_file = '../models/sequence_summary.pkl'
with open(summary_file, 'wb') as f:
    pickle.dump(sequence_summary, f)
print(f"💾 Sequence summary saved to: {summary_file}")

print(f"\n🎯 LSTM SEQUENCE CREATION SUMMARY:")
print(f"✅ Training sequences: {X_train.shape[0]} samples")
print(f"✅ Validation sequences: {X_val.shape[0]} samples")
print(f"✅ Test sequences: {X_test.shape[0]} samples")
print(f"✅ Input shape: {X_train.shape} (samples, timesteps, features)")
print(f"✅ Sequence length: {SEQUENCE_LENGTH} periods (10 days of 4H data)")
print(f"✅ {len(target_columns)} direction targets ready for multi-output training")
print(f"✅ All sequences saved and ready for LSTM model building")

print("\n=== SUBSTEP 2.4 COMPLETE ===")
print("🎉 STEP 2: DATA PREPROCESSING FULLY COMPLETE!")
print("🚀 Ready to proceed to STEP 3: LSTM MODEL DEVELOPMENT")
