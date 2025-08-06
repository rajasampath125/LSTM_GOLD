import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.metrics import BinaryAccuracy, Precision, Recall
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

print("=== SUBSTEP 3.3: LSTM MODEL TRAINING ===")

# Load model architecture
print("3.3.1 LOADING MODEL AND DATA:")
with open('../models/lstm_architecture.pkl', 'rb') as f:
    model_info = pickle.load(f)

model = model_info['model']
target_columns = model_info['target_columns']

print(f"✅ Model loaded: {model_info['total_params']:,} parameters")
print(f"✅ Target columns: {target_columns}")

print("\n3.3.2 RECOMPILING MODEL FOR TRAINING:")
# Recompile the model since compilation info was lost in pickle

# Configure loss functions and metrics for each output
loss_functions = {}
metrics = {}

for target in target_columns:
    loss_functions[f'output_{target}'] = BinaryCrossentropy(from_logits=False)
    metrics[f'output_{target}'] = [
        BinaryAccuracy(name=f'accuracy_{target}'),
        Precision(name=f'precision_{target}'),
        Recall(name=f'recall_{target}')
    ]

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss=loss_functions,
    metrics=metrics
)

print("✅ Model recompiled successfully for training!")

# Load sequence data
with open('../data/lstm_sequences.pkl', 'rb') as f:
    sequences_data = pickle.load(f)

X_train = sequences_data['X_train']
X_val = sequences_data['X_val']
X_test = sequences_data['X_test']
y_train_dict = sequences_data['y_train_dict']
y_val_dict = sequences_data['y_val_dict']
y_test_dict = sequences_data['y_test_dict']

print(f"✅ Training data: {X_train.shape}")
print(f"✅ Validation data: {X_val.shape}")
print(f"✅ Test data: {X_test.shape}")

print("\n3.3.3 PREPARING TRAINING DATA:")

# Use only samples where all targets are valid
valid_train_mask = np.ones(len(X_train), dtype=bool)
valid_val_mask = np.ones(len(X_val), dtype=bool)

for target in target_columns:
    valid_train_mask &= ~np.isnan(y_train_dict[target])
    valid_val_mask &= ~np.isnan(y_val_dict[target])

X_train_clean = X_train[valid_train_mask]
X_val_clean = X_val[valid_val_mask]

print(f"Clean training samples: {len(X_train_clean)}")
print(f"Clean validation samples: {len(X_val_clean)}")

# Prepare target dictionaries
y_train_clean = {}
y_val_clean = {}

for target in target_columns:
    y_train_clean[f'output_{target}'] = y_train_dict[target][valid_train_mask].astype(np.float32)
    y_val_clean[f'output_{target}'] = y_val_dict[target][valid_val_mask].astype(np.float32)
    
    up_pct_train = np.mean(y_train_clean[f'output_{target}']) * 100
    up_pct_val = np.mean(y_val_clean[f'output_{target}']) * 100
    print(f"✅ {target}: Train {up_pct_train:.1f}% up, Val {up_pct_val:.1f}% up")

print("\n3.3.4 TRAINING CONFIGURATION:")

# Create callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1,
        mode='min'
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1,
        mode='min'
    ),
    ModelCheckpoint(
        filepath='../models/best_lstm_model.keras',
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False,
        mode='min',
        verbose=1
    )
]

print("✅ Callbacks configured (class weights removed for multi-output compatibility)")

print("\n3.3.5 MODEL TRAINING:")
print("🚀 Starting LSTM training for gold direction prediction...")
print("📊 Training progress will be displayed below:")
print("=" * 80)

# Training parameters
BATCH_SIZE = 32
EPOCHS = 100

# Start training
start_time = time.time()

try:
    history = model.fit(
        x=X_train_clean,
        y=y_train_clean,
        validation_data=(X_val_clean, y_val_clean),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        # FIXED: Removed class_weight (not supported for multi-output models)
        verbose=1,
        shuffle=False  # Preserve temporal order
    )
    
    training_time = time.time() - start_time
    print("=" * 80)
    print(f"\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print(f"⏱️  Total training time: {training_time/60:.1f} minutes")
    
except Exception as e:
    print(f"❌ Training failed: {e}")
    raise

print("\n3.3.6 TRAINING RESULTS SUMMARY:")

# Get final epoch metrics
final_epoch = len(history.history['loss'])
print(f"Training completed after {final_epoch} epochs")

# Display final metrics for each target
print("\nFinal Direction Prediction Results:")
for target in target_columns:
    try:
        train_acc = history.history[f'output_{target}_accuracy_{target}'][-1]
        val_acc = history.history[f'val_output_{target}_accuracy_{target}'][-1]
        
        train_prec = history.history[f'output_{target}_precision_{target}'][-1]
        val_prec = history.history[f'val_output_{target}_precision_{target}'][-1]
        
        print(f"\n{target}:")
        print(f"  Training   - Accuracy: {train_acc:.3f} ({train_acc*100:.1f}%), Precision: {train_prec:.3f}")
        print(f"  Validation - Accuracy: {val_acc:.3f} ({val_acc*100:.1f}%), Precision: {val_prec:.3f}")
        
        # Calculate improvement over random guessing (50%)
        val_improvement = (val_acc - 0.5) / 0.5 * 100
        print(f"  Improvement over random: {val_improvement:+.1f}%")
        
    except KeyError as e:
        print(f"{target}: Metrics not found - {e}")

# Show training progression
print(f"\nTraining Loss Progression:")
print(f"  Initial loss: {history.history['loss'][0]:.4f}")
print(f"  Final loss: {history.history['loss'][-1]:.4f}")
print(f"  Best val_loss: {min(history.history['val_loss']):.4f}")

print("\n3.3.7 SAVING TRAINING RESULTS:")
training_results = {
    'history': history.history,
    'training_time': training_time,
    'final_epoch': final_epoch,
    'target_columns': target_columns,
    'training_samples': len(X_train_clean),
    'validation_samples': len(X_val_clean)
}

history_file = '../models/training_history.pkl'
with open(history_file, 'wb') as f:
    pickle.dump(training_results, f)
print(f"💾 Training history saved to: {history_file}")

print(f"\n🏆 LSTM GOLD DIRECTION PREDICTION - TRAINING SUCCESS!")
print(f"✅ Model trained on {len(X_train_clean)} sequences of gold price patterns")
print(f"✅ Simultaneous prediction of 5 time horizons (8H, 16H, 1D, 3D, 5D)")
print(f"✅ Best model saved automatically during training")
print(f"✅ Training completed in {training_time/60:.1f} minutes")
print(f"✅ Ready for model evaluation and live prediction testing!")

print("\n=== SUBSTEP 3.3 COMPLETE ===")
print("🎯 LSTM successfully trained for gold direction prediction!")
print("🚀 Ready for Substep 3.4: Model Evaluation and Testing!")
