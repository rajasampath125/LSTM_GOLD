import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.metrics import BinaryAccuracy, Precision, Recall
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

print("=== SUBSTEP 3.2: MODEL COMPILATION AND CONFIGURATION ===")

# Load the model architecture
print("3.2.1 LOADING MODEL ARCHITECTURE:")
with open('../models/lstm_architecture.pkl', 'rb') as f:
    model_info = pickle.load(f)

model = model_info['model']
output_names = model_info['output_names']
target_columns = model_info['target_columns']

print(f"✅ Model loaded successfully")
print(f"   Total parameters: {model_info['total_params']:,}")
print(f"   Target columns: {len(target_columns)}")
print(f"   Output names: {output_names}")

print("\n3.2.2 COMPILATION CONFIGURATION:")
print("📋 Multi-output compilation strategy:")
print("   - Optimizer: Adam with adaptive learning rate")
print("   - Loss: Binary crossentropy for each direction output")
print("   - Metrics: Accuracy, Precision, Recall for each output")
print("   - Class weights: Balanced to handle slight direction imbalance")

# Define compilation parameters
LEARNING_RATE = 0.001
BETA_1 = 0.9
BETA_2 = 0.999
EPSILON = 1e-7

print(f"\n3.2.3 OPTIMIZER CONFIGURATION:")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Beta 1 (momentum): {BETA_1}")
print(f"  Beta 2 (RMSprop): {BETA_2}")
print(f"  Epsilon: {EPSILON}")

# Create optimizer
optimizer = Adam(
    learning_rate=LEARNING_RATE,
    beta_1=BETA_1,
    beta_2=BETA_2,
    epsilon=EPSILON
)

print("✅ Adam optimizer configured")

print("\n3.2.4 LOSS FUNCTION CONFIGURATION:")
# Configure loss functions for each output
loss_functions = {}
loss_weights = {}

for target in target_columns:
    # Binary crossentropy for direction classification
    loss_functions[f'output_{target}'] = BinaryCrossentropy(
        from_logits=False,  # Using sigmoid activation
        label_smoothing=0.0,  # No label smoothing for now
        name=f'bce_{target}'
    )
    # Equal weight for all horizons initially
    loss_weights[f'output_{target}'] = 1.0
    print(f"✅ Binary crossentropy configured for {target}")

print(f"   Total loss functions: {len(loss_functions)}")
print(f"   Loss weights: Equal (1.0) for all horizons")

print("\n3.2.5 METRICS CONFIGURATION:")
# Configure metrics for each output
metrics = {}

for target in target_columns:
    metrics[f'output_{target}'] = [
        BinaryAccuracy(name=f'accuracy_{target}'),
        Precision(name=f'precision_{target}'),
        Recall(name=f'recall_{target}')
    ]
    print(f"✅ Accuracy, Precision, Recall configured for {target}")

print(f"   Total metrics per output: 3")
print(f"   Total tracked metrics: {len(target_columns) * 3}")

print("\n3.2.6 MODEL COMPILATION:")
print("Compiling multi-output LSTM model...")

try:
    model.compile(
        optimizer=optimizer,
        loss=loss_functions,
        loss_weights=loss_weights,
        metrics=metrics
    )
    print("✅ Model compiled successfully!")
    
    # FIXED: Verify compilation with correct attributes
    print(f"   Optimizer: {model.optimizer.__class__.__name__}")
    print(f"   Learning rate: {model.optimizer.learning_rate.numpy():.6f}")
    print(f"   Number of outputs: {len(model.outputs)}")
    print(f"   Model compiled: {model.compiled}")
    
except Exception as e:
    print(f"❌ Model compilation failed: {e}")
    raise

print("\n3.2.7 TRAINING CALLBACKS CONFIGURATION:")
print("📋 Callback strategy for optimal training:")
print("   - EarlyStopping: Prevent overfitting")
print("   - ReduceLROnPlateau: Adaptive learning rate")
print("   - ModelCheckpoint: Save best model")

# Early Stopping callback
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,  # Wait 15 epochs without improvement
    restore_best_weights=True,
    verbose=1,
    mode='min'
)

# Learning Rate Reduction callback
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,  # Reduce LR by half
    patience=8,  # Wait 8 epochs without improvement
    min_lr=1e-6,  # Minimum learning rate
    verbose=1,
    mode='min'
)

# Model Checkpoint callback
checkpoint = ModelCheckpoint(
    filepath='../models/best_lstm_model.keras',
    monitor='val_loss',
    save_best_only=True,
    save_weights_only=False,
    mode='min',
    verbose=1
)

callbacks = [early_stopping, reduce_lr, checkpoint]

print("✅ EarlyStopping: patience=15, monitor=val_loss")
print("✅ ReduceLROnPlateau: factor=0.5, patience=8")
print("✅ ModelCheckpoint: save best model during training")

print("\n3.2.8 CLASS WEIGHT CALCULATION:")
print("Calculating class weights for balanced training...")

# Load sequence data to calculate class weights
with open('../data/lstm_sequences.pkl', 'rb') as f:
    sequences_data = pickle.load(f)

y_train_dict = sequences_data['y_train_dict']

# Calculate class weights for each target
class_weights = {}
for target in target_columns:
    y_target = y_train_dict[target]
    valid_mask = ~np.isnan(y_target)
    y_valid = y_target[valid_mask]
    
    # Calculate class distribution
    n_negative = np.sum(y_valid == 0)
    n_positive = np.sum(y_valid == 1)
    total = len(y_valid)
    
    # Calculate balanced class weights
    weight_negative = total / (2 * n_negative) if n_negative > 0 else 1.0
    weight_positive = total / (2 * n_positive) if n_positive > 0 else 1.0
    
    class_weights[f'output_{target}'] = {0: weight_negative, 1: weight_positive}
    
    print(f"✅ {target}:")
    print(f"   Negative samples: {n_negative} (weight: {weight_negative:.3f})")
    print(f"   Positive samples: {n_positive} (weight: {weight_positive:.3f})")

print("\n3.2.9 TRAINING CONFIGURATION SUMMARY:")
training_config = {
    'batch_size': 32,
    'epochs': 100,
    'validation_split': None,  # Using separate validation data
    'callbacks': callbacks,
    'class_weight': class_weights,
    'verbose': 1,
    'shuffle': False  # Important: Don't shuffle time series data
}

print("📋 Training parameters:")
print(f"   Batch size: {training_config['batch_size']}")
print(f"   Max epochs: {training_config['epochs']}")
print(f"   Validation data: Separate validation set")
print(f"   Data shuffling: {training_config['shuffle']} (preserves time order)")
print(f"   Class weights: Balanced for all targets")
print(f"   Callbacks: {len(training_config['callbacks'])} configured")

print("\n3.2.10 SAVE COMPILED MODEL AND CONFIG:")
# Save compiled model and configuration
compiled_model_info = {
    'model': model,
    'training_config': training_config,
    'class_weights': class_weights,
    'callbacks': callbacks,
    'target_columns': target_columns,
    'output_names': output_names,
    'optimizer_config': {
        'learning_rate': LEARNING_RATE,
        'beta_1': BETA_1,
        'beta_2': BETA_2,
        'epsilon': EPSILON
    }
}

compiled_model_file = '../models/compiled_lstm_model.pkl'
with open(compiled_model_file, 'wb') as f:
    pickle.dump(compiled_model_info, f)
print(f"💾 Compiled model saved to: {compiled_model_file}")

# Test compilation with dummy data
print("\n3.2.11 COMPILATION VERIFICATION:")
try:
    # Load a small batch of training data for testing
    X_train = sequences_data['X_train']
    test_batch = X_train[:2]
    
    # Test forward pass
    predictions = model.predict(test_batch, verbose=0)
    print("✅ Forward pass test successful!")
    print(f"   Input shape: {test_batch.shape}")
    print(f"   Output shapes: {[pred.shape for pred in predictions]}")
    
    # Verify loss calculation
    y_test_batch = {}
    for i, target in enumerate(target_columns):
        y_test_batch[f'output_{target}'] = np.array([[0.0], [1.0]])  # Dummy labels
    
    # Test loss calculation
    loss_value = model.evaluate(test_batch, y_test_batch, verbose=0)
    print("✅ Loss calculation test successful!")
    print(f"   Total loss: {loss_value[0]:.4f}")
    
except Exception as e:
    print(f"❌ Compilation verification failed: {e}")
    raise

print(f"\n🎯 MODEL COMPILATION SUMMARY:")
print(f"✅ Multi-output LSTM compiled for 5 direction predictions")
print(f"✅ Adam optimizer with learning rate {LEARNING_RATE}")
print(f"✅ Binary crossentropy loss for each prediction horizon")
print(f"✅ Accuracy, Precision, Recall metrics for each output")
print(f"✅ Balanced class weights calculated from training data")
print(f"✅ Training callbacks configured (early stopping, LR reduction)")
print(f"✅ Model verified and ready for training!")

print("\n=== SUBSTEP 3.2 COMPLETE ===")
print("🎯 LSTM model compiled and ready for training!")
