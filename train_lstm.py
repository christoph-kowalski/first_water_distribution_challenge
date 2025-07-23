# ==============================================================================
#  COMPLETE SCRIPT FOR EPISODIC LSTM TRAINING
# ==============================================================================
#
#  This script is adjusted for data stored in an RL-style format with
#  separate 'obs_*' and 'action_*' keys per timestep. It correctly handles
#  episodic boundaries to prevent data leakage between experiments.
#
#  Key Features of this Version:
#  1. Loads data from named arrays (obs_0, ..., action_0, ...).
#  2. Stacks observations and actions into a single feature matrix.
#  3. Creates training sequences in an "episode-aware" manner, never
#     crossing the boundary between experiments.
#  4. The model is trained to predict future observations based on
#     past observations and actions.
#
# ==============================================================================

import os
import numpy as np
#import tensorflow as tf
#from tensorflow.keras.models import Sequential, load_model
#from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
#from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

print(f"TensorFlow Version: {tf.__version__}")

# ==============================================================================
#  CONFIGURATION
# ==============================================================================
# --- Data Structure Parameters (ADJUST TO YOUR DATA) ---
DATA_DIR = "./train_data_100/parallel/"
NUM_OBS_FEATURES = 19   # Number of 'obs_*' keys (0 to 18)
NUM_ACTION_FEATURES = 5 # Number of 'action_*' keys (0 to 4)
EPISODE_LENGTH = 864    # Number of steps in each experiment
TOTAL_STEPS_PER_FILE = 86400 # Total steps in one npz file

# The model's input will have this many features
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES
# The model's output will predict only the observations
NUM_TARGET_FEATURES = NUM_OBS_FEATURES

# --- Model & Training Parameters ---
LOOKBACK = 24           # Use the last 24 timesteps as input
HORIZON = 10             # Predict the state 3 timesteps into the future
LSTM_UNITS_1 = 128      # Neurons in the first LSTM layer
LSTM_UNITS_2 = 64       # Neurons in the second LSTM layer
DENSE_UNITS = 64        # Neurons in the Dense layer
DROPOUT_RATE = 0.2      # Dropout for regularization
EPOCHS = 100            # Max number of training epochs
BATCH_SIZE = 128        # Batch size for training

# --- File Paths ---
SCALER_PATH = 'train_data_100/data_scaler_episodic_horizon_10.gz'
BEST_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_horizon_10.h5'


# ==============================================================================
#  HELPER FUNCTIONS
# ==============================================================================

def generate_dummy_episodic_data(file_path):
    """Generates a single dummy npz file with the specified episodic structure."""
    print(f"Generating dummy data at {file_path}...")
    
    # First, create a single large array to simulate the dynamics easily
    full_sim_data = np.zeros((TOTAL_STEPS_PER_FILE, NUM_TOTAL_INPUT_FEATURES))
    
    num_episodes = TOTAL_STEPS_PER_FILE // EPISODE_LENGTH
    
    for i in range(num_episodes):
        start_idx = i * EPISODE_LENGTH
        end_idx = start_idx + EPISODE_LENGTH
        
        # Reset at the start of each episode
        full_sim_data[start_idx, :NUM_OBS_FEATURES] = 1.5 + np.random.rand(NUM_OBS_FEATURES) * 0.5
        
        for t in range(start_idx + 1, end_idx):
            # Actions are random for this dummy data
            full_sim_data[t, NUM_OBS_FEATURES:] = np.random.rand(NUM_ACTION_FEATURES) * 5.0

            # Obs dynamics
            decay = 0.99 - np.random.rand(NUM_OBS_FEATURES) * 0.02
            influence_from_actions = np.dot(full_sim_data[t-1, NUM_OBS_FEATURES:].reshape(1, -1), np.random.rand(NUM_ACTION_FEATURES, NUM_OBS_FEATURES)) / 20.0
            full_sim_data[t, :NUM_OBS_FEATURES] = full_sim_data[t-1, :NUM_OBS_FEATURES] * decay + influence_from_actions

    # Ensure no negative values
    full_sim_data = np.maximum(full_sim_data, 0)
    
    # Now, create the dictionary to save in the specified format
    data_to_save = {}
    for i in range(NUM_OBS_FEATURES):
        data_to_save[f'obs_{i}'] = full_sim_data[:, i]
    for i in range(NUM_ACTION_FEATURES):
        data_to_save[f'action_{i}'] = full_sim_data[:, NUM_OBS_FEATURES + i]
    
    # Add other dummy keys
    data_to_save['episode_id'] = np.repeat(np.arange(num_episodes), EPISODE_LENGTH)
    data_to_save['step'] = np.tile(np.arange(EPISODE_LENGTH), num_episodes)
    data_to_save['reward'] = np.random.randn(TOTAL_STEPS_PER_FILE)
    data_to_save['done'] = (data_to_save['step'] == EPISODE_LENGTH - 1)

    np.savez(file_path, **data_to_save)
    print("Dummy data generation complete.")


def load_and_restructure_data(directory, file_list):
    """
    Loads data from npz files with obs/action keys and restructures
    it into a single (samples, features) array.
    """
    all_data_list = []
    print("Loading and restructuring data...")
    for file_name in file_list:
        file_path = os.path.join(directory, file_name)
        with np.load(file_path) as data_file:
            # Check if keys exist
            if 'obs_0' not in data_file or 'action_0' not in data_file:
                raise KeyError(f"Required 'obs_0' or 'action_0' not found in {file_path}")
            
            # Stack observations
            obs_arrays = [data_file[f'obs_{i}'] for i in range(NUM_OBS_FEATURES)]
            obs_stack = np.stack(obs_arrays, axis=1)
            
            # Stack actions
            action_arrays = [data_file[f'action_{i}'] for i in range(NUM_ACTION_FEATURES)]
            action_stack = np.stack(action_arrays, axis=1)
            
            # Combine obs and actions into a single feature matrix
            combined_features = np.concatenate([obs_stack, action_stack], axis=1)
            all_data_list.append(combined_features)
            
    return np.concatenate(all_data_list, axis=0)


def create_episodic_sequences(data, lookback, horizon, episode_len):
    """
    Creates sequences for LSTM training, respecting episode boundaries.
    """
    all_X, all_y = [], []
    num_episodes = len(data) // episode_len
    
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
            target_index = j + lookback + horizon - 1
            y = episode_data[target_index, :NUM_TARGET_FEATURES] # Only obs features
            
            all_X.append(X)
            all_y.append(y)
            
    return np.array(all_X), np.array(all_y)


# ==============================================================================
#  MAIN EXECUTION SCRIPT
# ==============================================================================

if __name__ == "__main__":
    
    # --- STEP 1: LOAD DATA (OR GENERATE DUMMY DATA) ---
    print("\n--- Step 1: Loading Data ---")
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    if len(npz_files) < 10:
        print(f"Fewer than 10 npz files found. Generating {10-len(npz_files)} dummy data files...")
        for i in range(10):
            file_path = os.path.join(DATA_DIR, f"episodic_sim_{i}.npz")
            if not os.path.exists(file_path):
                generate_dummy_episodic_data(file_path)
    
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    full_dataset = load_and_restructure_data(DATA_DIR, npz_files)
    print(f"Shape of the restructured full dataset: {full_dataset.shape}")
    assert full_dataset.shape[1] == NUM_TOTAL_INPUT_FEATURES, "Feature dimension mismatch."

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
    # Shuffling is now safe because each (X, y) pair is an independent sample
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape},   y_val shape: {y_val.shape}")

    # --- STEP 4: BUILD THE LSTM MODEL ---
    print("\n--- Step 4: Building the LSTM Model ---")
    model = Sequential([
        Input(shape=(LOOKBACK, NUM_TOTAL_INPUT_FEATURES)), # Input includes obs + actions
        LSTM(units=LSTM_UNITS_1, return_sequences=True),
        Dropout(DROPOUT_RATE),
        LSTM(units=LSTM_UNITS_2),
        Dropout(DROPOUT_RATE),
        Dense(units=DENSE_UNITS, activation='relu'),
        Dense(units=NUM_TARGET_FEATURES) # Output predicts only obs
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
        callbacks=[model_checkpoint, early_stopping]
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

    # Load best model for evaluation
    best_model = load_model(BEST_MODEL_PATH)
    predictions_scaled = best_model.predict(X_val)

    # To inverse transform, create a dummy array with the shape the scaler expects
    dummy_array_shape = (len(predictions_scaled), NUM_TOTAL_INPUT_FEATURES)
    
    # Inverse transform predictions
    dummy_predictions = np.zeros(dummy_array_shape)
    dummy_predictions[:, :NUM_TARGET_FEATURES] = predictions_scaled
    predictions_original = scaler.inverse_transform(dummy_predictions)[:, :NUM_TARGET_FEATURES]

    # Inverse transform true values for comparison
    dummy_y_val = np.zeros(dummy_array_shape)
    dummy_y_val[:, :NUM_TARGET_FEATURES] = y_val
    y_val_original = scaler.inverse_transform(dummy_y_val)[:, :NUM_TARGET_FEATURES]

    # Plot prediction vs true for a specific observation feature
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
    plt.savefig("true_vs_predicted.png")

    print("\nTraining process complete.")
    print(f"Best model saved to '{BEST_MODEL_PATH}'")
    print(f"Scaler saved to '{SCALER_PATH}'")
