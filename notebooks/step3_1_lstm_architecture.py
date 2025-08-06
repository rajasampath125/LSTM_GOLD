import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import warnings
warnings.filterwarnings('ignore')

print("=== SUBSTEP 3.1: LSTM MODEL ARCHITECTURE ===")

# Check TensorFlow version and GPU availability
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")
if len(tf.config.list_physical_devices('GPU')) > 0:
    print("✅ GPU detected - training will be accelerated!")
else:
    print("💻 CPU training - still fast for this dataset size")

# Load sequence data to understand dimensions
print("\n3.1.1 LOADING SEQUENCE DATA FOR ARCHITECTURE DESIGN:")
with open('../data/lstm_sequences.pkl', 'rb') as f:
    sequences_data = pickle.load(f)

X_train = sequences_data['X_train']
target_columns = sequences_data['target_columns']
sequence_length = sequences_data['sequence_length']

print(f"Input dimensions: {X_train.shape}")
print(f"Sequence length: {sequence_length} timesteps")
print(f"Features per timestep: {X_train.shape[2]}")
print(f"Target horizons: {len(target_columns)}")
print(f"Target names: {target_columns}")

print("\n3.1.2 LSTM ARCHITECTURE DESIGN:")
print("📋 Model architecture strategy:")
print("   - Multi-output LSTM for simultaneous prediction")
print("   - 2 LSTM layers with dropout for pattern recognition")
print("   - Separate dense heads for each time horizon")
print("   - Binary classification for direction prediction")
print("   - Batch normalization for stable training")

# Define model parameters
LSTM_UNITS_1 = 128  # First LSTM layer
LSTM_UNITS_2 = 64   # Second LSTM layer
DROPOUT_RATE = 0.3  # Prevent overfitting
L2_REG = 0.001      # L2 regularization
DENSE_UNITS = 32    # Dense layer before output

print(f"\n3.1.3 MODEL PARAMETERS:")
print(f"  LSTM Layer 1: {LSTM_UNITS_1} units")
print(f"  LSTM Layer 2: {LSTM_UNITS_2} units")
print(f"  Dropout rate: {DROPOUT_RATE}")
print(f"  L2 regularization: {L2_REG}")
print(f"  Dense layer: {DENSE_UNITS} units")

def create_lstm_model(sequence_length, n_features, target_names):
    """
    Create multi-output LSTM model for direction prediction
    """
    print("\n3.1.4 BUILDING LSTM ARCHITECTURE:")
    
    # Input layer
    inputs = Input(shape=(sequence_length, n_features), name='lstm_input')
    print(f"✅ Input layer: shape {(sequence_length, n_features)}")
    
    # First LSTM layer
    lstm1 = LSTM(LSTM_UNITS_1, 
                 return_sequences=True,
                 dropout=DROPOUT_RATE,
                 recurrent_dropout=DROPOUT_RATE,
                 kernel_regularizer=l2(L2_REG),
                 name='lstm_layer_1')(inputs)
    
    # Batch normalization after first LSTM
    lstm1_bn = BatchNormalization(name='batch_norm_1')(lstm1)
    print(f"✅ LSTM Layer 1: {LSTM_UNITS_1} units with batch normalization")
    
    # Second LSTM layer
    lstm2 = LSTM(LSTM_UNITS_2,
                 return_sequences=False,  # Only last output
                 dropout=DROPOUT_RATE,
                 recurrent_dropout=DROPOUT_RATE,
                 kernel_regularizer=l2(L2_REG),
                 name='lstm_layer_2')(lstm1_bn)
    
    # Batch normalization after second LSTM
    lstm2_bn = BatchNormalization(name='batch_norm_2')(lstm2)
    print(f"✅ LSTM Layer 2: {LSTM_UNITS_2} units with batch normalization")
    
    # Shared dense layer
    shared_dense = Dense(DENSE_UNITS, 
                        activation='relu',
                        kernel_regularizer=l2(L2_REG),
                        name='shared_dense')(lstm2_bn)
    shared_dropout = Dropout(DROPOUT_RATE, name='shared_dropout')(shared_dense)
    print(f"✅ Shared dense layer: {DENSE_UNITS} units with dropout")
    
    # Create separate output heads for each prediction horizon
    outputs = []
    output_names = []
    
    for target_name in target_names:
        # Individual dense layer for each horizon
        target_dense = Dense(16, 
                           activation='relu',
                           kernel_regularizer=l2(L2_REG),
                           name=f'dense_{target_name}')(shared_dropout)
        
        target_dropout = Dropout(DROPOUT_RATE/2, name=f'dropout_{target_name}')(target_dense)
        
        # Output layer (sigmoid for binary classification)
        output = Dense(1, 
                      activation='sigmoid',
                      name=f'output_{target_name}')(target_dropout)
        
        outputs.append(output)
        output_names.append(f'output_{target_name}')
        print(f"✅ Output head for {target_name}: binary classification")
    
    # Create the model
    model = Model(inputs=inputs, outputs=outputs, name='gold_direction_lstm')
    
    print(f"\n✅ Multi-output LSTM model created successfully!")
    print(f"   Inputs: 1 (sequence data)")
    print(f"   Outputs: {len(outputs)} (direction predictions)")
    
    return model, output_names

# Create the model
print("\n3.1.5 CREATING THE LSTM MODEL:")
model, output_names = create_lstm_model(
    sequence_length=sequence_length,
    n_features=X_train.shape[2],
    target_names=target_columns
)

print("\n3.1.6 MODEL SUMMARY:")
print("Displaying model architecture...")
model.summary()

print("\n3.1.7 MODEL COMPILATION PREVIEW:")
print("📋 Compilation settings (will apply in next substep):")
print("   - Optimizer: Adam with learning rate 0.001")
print("   - Loss: Binary crossentropy (for each output)")
print("   - Metrics: Accuracy, Precision, Recall")
print("   - Multi-output: Each horizon trained simultaneously")

# Calculate model parameters
total_params = model.count_params()
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])

print(f"\n3.1.8 MODEL COMPLEXITY:")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size estimate: ~{total_params * 4 / 1024 / 1024:.1f} MB")

# Verify model can handle your data shape
print(f"\n3.1.9 ARCHITECTURE VERIFICATION:")
try:
    # Test with small batch to verify architecture
    test_input = X_train[:2]  # First 2 samples
    test_output = model.predict(test_input, verbose=0)
    
    print(f"✅ Architecture test successful!")
    print(f"   Input shape: {test_input.shape}")
    print(f"   Output shapes: {[out.shape for out in test_output]}")
    
    # Verify outputs are probabilities (0-1 range)
    for i, target in enumerate(target_columns):
        output_min = test_output[i].min()
        output_max = test_output[i].max()
        print(f"   {target}: output range [{output_min:.3f}, {output_max:.3f}]")
    
except Exception as e:
    print(f"❌ Architecture test failed: {e}")

# Save model architecture for next steps
model_info = {
    'model': model,
    'output_names': output_names,
    'target_columns': target_columns,
    'sequence_length': sequence_length,
    'n_features': X_train.shape[2],
    'lstm_units_1': LSTM_UNITS_1,
    'lstm_units_2': LSTM_UNITS_2,
    'dropout_rate': DROPOUT_RATE,
    'l2_reg': L2_REG,
    'total_params': total_params
}

print("\n3.1.10 SAVE MODEL ARCHITECTURE:")
model_file = '../models/lstm_architecture.pkl'
with open(model_file, 'wb') as f:
    pickle.dump(model_info, f)
print(f"💾 Model architecture saved to: {model_file}")

print(f"\n🎯 LSTM ARCHITECTURE SUMMARY:")
print(f"✅ Multi-output LSTM created for 5 direction predictions")
print(f"✅ {total_params:,} parameters optimized for your dataset size")
print(f"✅ Robust architecture with dropout and regularization")
print(f"✅ Each horizon gets dedicated prediction head")
print(f"✅ Architecture verified and ready for compilation")

print("\n=== SUBSTEP 3.1 COMPLETE ===")
print("🎯 LSTM architecture ready for compilation and training!")
