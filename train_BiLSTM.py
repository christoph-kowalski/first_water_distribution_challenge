# ==============================================================================
#  COMPLETE SCRIPT FOR EPISODIC LSTM TRAINING (USER-PROVIDED DATA ONLY)
# ==============================================================================
#
#  This script is designed to train an LSTM model on user-provided data
#  that is stored in an RL-style format with separate 'obs_*' and 'action_*'
#  keys. It correctly handles episodic boundaries to prevent data leakage.
#
#  **Prerequisites:**
#  1. You MUST have your .npz data files in the directory specified by the
#     `DATA_DIR` variable.
#  2. The script will exit with an error if the directory or data is not found.
#
# ==============================================================================

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

print(f"TensorFlow Version: {tf.__version__}")

# ==============================================================================
#  CONFIGURATION
# ==============================================================================
# --- Data Structure Parameters (ADJUST TO YOUR DATA) ---
DATA_DIR = "./train_data_100/parallel"  # IMPORTANT: Your .npz files must be in here.
NUM_OBS_FEATURES = 19      # Number of 'obs_*' keys (0 to 18)
NUM_ACTION_FEATURES = 5    # Number of 'action_*' keys (0 to 4)
EPISODE_LENGTH = 864       # Number of steps in each experiment

# The model's input will have this many features
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES + 1
# The model's output will predict only the observations
NUM_TARGET_FEATURES = NUM_OBS_FEATURES

# --- Model & Training Parameters ---
LOOKBACK = 12           # Use the last 24 timesteps as input
HORIZON = 15             # Predict the state 3 timesteps into the future
LSTM_UNITS_1 = 256      # Neurons in the first LSTM layer
LSTM_UNITS_2 = 128      # Neurons in the second LSTM layer
DENSE_UNITS = 64        # Neurons in the Dense layer
DROPOUT_RATE = 0.2      # Dropout for regularization
EPOCHS = 100            # Max number of training epochs
BATCH_SIZE = 128        # Batch size for training

# --- File Paths ---
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz'
BEST_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_biLSTM_big_net_new.h5'

# ==============================================================================
#  HELPER FUNCTIONS
# ==============================================================================

def load_and_restructure_data(directory, file_list):
    """
    Loads data from npz files with obs/action keys and restructures
    it into a single (samples, features) array.
    """
    all_data_list = []
    print(f"Loading and restructuring data from {len(file_list)} files...")
    for file_name in file_list:
        file_path = os.path.join(directory, file_name)
        try:
            with np.load(file_path) as data_file:
                # Stack observations
                obs_arrays = [data_file[f'obs_{i}'] for i in range(NUM_OBS_FEATURES)]
                obs_stack = np.stack(obs_arrays, axis=1)
                
                # Stack actions
                action_arrays = [data_file[f'action_{i}'] for i in range(NUM_ACTION_FEATURES)]
                action_stack = np.stack(action_arrays, axis=1)

                # Stack Step
                step_array = data_file['step'].reshape(-1, 1)

                # Combine obs and actions into a single feature matrix
                combined_features = np.concatenate([obs_stack, action_stack, step_array], axis=1)
                all_data_list.append(combined_features)
        except (KeyError, FileNotFoundError) as e:
            print(f"Error processing file {file_path}: {e}")
            print("Please ensure all files have the correct format and keys.")
            sys.exit(1) # Exit the script
            
    return np.concatenate(all_data_list, axis=0)


def create_episodic_sequences(data, lookback, horizon, episode_len):
    """
    Creates sequences for LSTM training, respecting episode boundaries.
    """
    all_X, all_y = [], []
    num_episodes = len(data) // episode_len
    
    if num_episodes == 0:
        print("Error: The total number of data points is less than one episode length.")
        print("Cannot create sequences. Please check your EPISODE_LENGTH setting.")
        sys.exit(1)

    print(f"Creating sequences for {num_episodes} episodes...")
    
    for i in range(num_episodes):
        start_of_episode = i * episode_len
        end_of_episode = start_of_episode + episode_len
        episode_data = data[start_of_episode:end_of_episode]
        
        # The number of sequences we can create in this single episode
        num_sequences_in_episode = episode_len - lookback - horizon + 1
        
        for j in range(num_sequences_in_episode):
            # Input window: from j to j + lookback
            input_end = j + lookback
            X = episode_data[j:input_end, :] # All features (obs + actions)
            
            # Target: The 'obs' part of the state at a future step
            target_start = input_end
            target_end = target_start + horizon
            y = episode_data[target_start:target_end, :NUM_TARGET_FEATURES] # Only obs features
            if target_end > len(episode_data):
               continue

            all_X.append(X)
            all_y.append(y)
            
    return np.array(all_X), np.array(all_y)

# ==============================================================================
#  MAIN EXECUTION SCRIPT
# ==============================================================================

if __name__ == "__main__":
    
    # --- STEP 1: VALIDATE AND LOAD DATA ---
    print("\n--- Step 1: Loading User-Provided Data ---")

    # Check if the data directory exists
    if not os.path.isdir(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Please create this directory and place your .npz data files inside.")
        sys.exit(1)

    # Find all .npz files in the directory
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]

    # Check if any files were found
    if not npz_files:
        print(f"Error: No .npz files found in the directory '{DATA_DIR}'.")
        print("The script cannot continue without data.")
        sys.exit(1)

    print(f"Found {len(npz_files)} data file(s). Proceeding with training.")
    full_dataset = load_and_restructure_data(DATA_DIR, npz_files)
    
    print(f"Shape of the restructured full dataset: {full_dataset.shape}")
    assert full_dataset.shape[1] == NUM_TOTAL_INPUT_FEATURES, "Feature dimension mismatch after loading."

    # --- STEP 2: PREPROCESS DATA ---
    print("\n--- Step 2: Preprocessing Data ---")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_dataset = scaler.fit_transform(full_dataset)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Data scaled and scaler saved to '{SCALER_PATH}'")

    X, y = create_episodic_sequences(scaled_dataset, LOOKBACK, HORIZON, EPISODE_LENGTH)
    print(f"Shape of X (input sequences): {X.shape}")
    print(f"Shape of y (target values): {y.shape}")

    # --- STEP 3: SPLIT DATA ---
    print("\n--- Step 3: Splitting Data into Training and Validation Sets ---")
    # Shuffling is safe because each (X, y) pair is an independent sample
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape},   y_val shape: {y_val.shape}")

    # --- STEP 4: BUILD THE LSTM MODEL ---
    print("\n--- Step 4: Building the LSTM Model ---")
    model = Sequential([
        Input(shape=(LOOKBACK, NUM_TOTAL_INPUT_FEATURES)), # Input includes obs + actions
        Bidirectional(LSTM(units=LSTM_UNITS_1, return_sequences=True)),
        Dropout(DROPOUT_RATE),
        Bidirectional(LSTM(units=LSTM_UNITS_2)),
        Dropout(DROPOUT_RATE),
        Dense(units=DENSE_UNITS, activation='relu'),
        Dense(units=HORIZON * NUM_TARGET_FEATURES), # Output predicts only obs
        tf.keras.layers.Reshape((HORIZON, NUM_TARGET_FEATURES))
    ])
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
    model.summary()

    # --- STEP 5: TRAIN THE MODEL ---
    print("\n--- Step 5: Training the Model ---")
    model_checkpoint = ModelCheckpoint(
        filepath=BEST_MODEL_PATH, save_best_only=True, monitor='val_loss', mode='min', verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=[model_checkpoint, early_stopping],
        verbose=0
    )

    # --- STEP 6: EVALUATE AND VISUALIZE ---
    print("\n--- Step 6: Evaluating and Visualizing Results ---")
    
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss Over Epochs')
    plt.ylabel('Loss (MSE)')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()

    print("Loading best model for final evaluation...")
    best_model = load_model(BEST_MODEL_PATH)
    predictions_scaled = best_model.predict(X_val)

    dummy_array_shape = (len(predictions_scaled), NUM_TOTAL_INPUT_FEATURES)
    
    dummy_predictions = np.zeros(dummy_array_shape)
    dummy_predictions[:, :NUM_TARGET_FEATURES] = predictions_scaled
    predictions_original = scaler.inverse_transform(dummy_predictions)[:, :NUM_TARGET_FEATURES]

    dummy_y_val = np.zeros(dummy_array_shape)
    dummy_y_val[:, :NUM_TARGET_FEATURES] = y_val
    y_val_original = scaler.inverse_transform(dummy_y_val)[:, :NUM_TARGET_FEATURES]

    obs_feature_to_plot = 0
    time_range_to_plot = 200
    
    plt.figure(figsize=(15, 7))
    plt.plot(y_val_original[:time_range_to_plot, obs_feature_to_plot], label='True Value', color='blue', marker='.')
    plt.plot(predictions_original[:time_range_to_plot, obs_feature_to_plot], label='Predicted Value', color='red', linestyle='--')
    plt.title(f'Prediction vs. True Value (Obs Feature {obs_feature_to_plot})')
    plt.xlabel(f'Sample index in validation set')
    plt.ylabel('Observation Value (Original Scale)')
    plt.legend()
    plt.grid(True)
    plt.savefig("true_vs_predicted_l12_h15steps_big_net.png")

    print("\nTraining process complete.")
    print(f"Best model saved to '{BEST_MODEL_PATH}'")
    print(f"Scaler saved to '{SCALER_PATH}'")
