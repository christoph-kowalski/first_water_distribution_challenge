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
LSTM_UNITS_1 = 64      # Neurons in the first LSTM layer
LSTM_UNITS_2 = 32     # Neurons in the second LSTM layer
DENSE_UNITS = 32        # Neurons in the Dense layer
DROPOUT_RATE = 0.2      # Dropout for regularization
EPOCHS = 100            # Max number of training epochs
BATCH_SIZE = 128        # Batch size for training

# --- File Paths ---
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz'
TEACHER_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_biLSTM_big_net_new.h5'
STUDENT_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5'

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
            sys.exit(1)  # Exit the script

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
            X = episode_data[j:input_end, :]  # All features (obs + actions)

            # Target: The 'obs' part of the state at a future step
            target_start = input_end
            target_end = target_start + horizon
            y = episode_data[target_start:target_end, :NUM_TARGET_FEATURES]  # Only obs features
            if target_end > len(episode_data):
                continue

            all_X.append(X)
            all_y.append(y)

    return np.array(all_X), np.array(all_y)

1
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

    if not os.path.exists(SCALER_PATH):
        print(f"Error: Scaler '{SCALER_PATH}' not found.")
        sys.exit(1)

    scaler = joblib.load(SCALER_PATH)
    scaled_dataset = scaler.transform(full_dataset)
    print(f"Scaler loaded from '{SCALER_PATH}'")

    X, y_ground_truth = create_episodic_sequences(scaled_dataset, LOOKBACK, HORIZON, EPISODE_LENGTH)

    if not os.path.exists(TEACHER_MODEL_PATH):
        print(f"Error: Teacher model '{TEACHER_MODEL_PATH}' not found.")
        sys.exit(1)

    teacher_model = load_model(TEACHER_MODEL_PATH)
    teacher_model.trainable = False

    y_teacher_pred = teacher_model.predict(X, batch_size=BATCH_SIZE)

    print(f"Shape of X (input sequences): {X.shape}")
    print(f"Shape of y (target values): {y_teacher_pred.shape}")

    # --- STEP 3: SPLIT DATA ---
    print("\n--- Step 3: Splitting Data into Training and Validation Sets ---")
    # Shuffling is safe because each (X, y) pair is an independent sample
    X_train, X_val, y_train, y_val = train_test_split(X, y_teacher_pred, test_size=0.2, shuffle=True, random_state=42)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape},   y_val shape: {y_val.shape}")

    # --- STEP 4: DEFINE & TRAIN STUDENT MODEL ---
    print("\n--- Step 4: Building and Training the Student Model (Distillation) ---")

    student_model = Sequential([
        Input(shape=(LOOKBACK, NUM_TOTAL_INPUT_FEATURES)),
        LSTM(LSTM_UNITS_1, return_sequences=True),
        Dropout(DROPOUT_RATE),
        LSTM(LSTM_UNITS_2),
        Dense(DENSE_UNITS, activation='relu'),
        Dense(HORIZON * NUM_TARGET_FEATURES),
        tf.keras.layers.Reshape((HORIZON, NUM_TARGET_FEATURES))
    ])

    student_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    student_model.summary()

    # --- STEP 5: TRAIN THE MODEL ---
    print("\n--- Step 5: Training the Model ---")
    model_checkpoint = ModelCheckpoint(
        filepath=STUDENT_MODEL_PATH, save_best_only=True, monitor='val_loss', mode='min', verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
    )

    # Training des Student-Modells mit "soft targets"
    history = student_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[model_checkpoint, early_stopping],
        verbose=0
    )

    # --- STEP 6: EVALUATE AND VISUALIZE ---
    print("\n--- Step 6: Evaluating and Visualizing Results ---")

    print(f"Best student model saved to '{STUDENT_MODEL_PATH}'")
    print(f"Scaler saved to '{SCALER_PATH}'")

    # Lade das beste Student-Modell
    print("Loading best student model for evaluation...")
    best_student_model = load_model(STUDENT_MODEL_PATH)

    # Student-Predictions auf Validation-Set
    predictions_scaled = best_student_model.predict(X_val)

    # Dummy-Arrays für Inverse-Transform
    dummy_array_shape = (len(predictions_scaled), NUM_TOTAL_INPUT_FEATURES)
    dummy_predictions = np.zeros(dummy_array_shape)
    dummy_predictions[:, :NUM_TARGET_FEATURES] = predictions_scaled
    predictions_original = scaler.inverse_transform(dummy_predictions)[:, :NUM_TARGET_FEATURES]

    # Teacher-Targets auf Validation-Set (für Vergleich)
    dummy_y_val = np.zeros(dummy_array_shape)
    dummy_y_val[:, :NUM_TARGET_FEATURES] = y_val
    y_val_original = scaler.inverse_transform(dummy_y_val)[:, :NUM_TARGET_FEATURES]

    # Ground Truth (falls verfügbar)
    _, _, y_gt_train, y_gt_val = train_test_split(X, y_ground_truth, test_size=0.2, shuffle=True, random_state=42)
    dummy_y_gt_val = np.zeros(dummy_array_shape)
    dummy_y_gt_val[:, :NUM_TARGET_FEATURES] = y_gt_val
    y_gt_val_original = scaler.inverse_transform(dummy_y_gt_val)[:, :NUM_TARGET_FEATURES]

    # Plot Loss (Training & Validation)
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Student Model Loss Over Epochs')
    plt.ylabel('Loss (MSE)')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Plot: Student vs. Teacher (auf Validation Set)
    obs_feature_to_plot = 0  # Index wählen, z. B. 0 = erstes Feature
    time_range_to_plot = 200

    plt.figure(figsize=(15, 7))
    plt.plot(y_val_original[:time_range_to_plot, obs_feature_to_plot], label='Teacher Target (Validation)',
             color='blue', marker='.')
    plt.plot(predictions_original[:time_range_to_plot, obs_feature_to_plot], label='Student Prediction', color='red',
             linestyle='--')
    plt.title(f'Student Prediction vs. Teacher Target (Obs Feature {obs_feature_to_plot})')
    plt.xlabel('Sample Index in Validation Set')
    plt.ylabel('Observation Value (Original Scale)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("student_vs_teacher_validation.png")
    plt.show()

    # OPTIONAL: Plot Student vs. Ground Truth
    plt.figure(figsize=(15, 7))
    plt.plot(y_gt_val_original[:time_range_to_plot, obs_feature_to_plot], label='Ground Truth', color='green',
             linestyle=':')
    plt.plot(predictions_original[:time_range_to_plot, obs_feature_to_plot], label='Student Prediction', color='red',
             linestyle='--')
    plt.title(f'Student Prediction vs. Ground Truth (Obs Feature {obs_feature_to_plot})')
    plt.xlabel('Sample Index in Validation Set')
    plt.ylabel('Observation Value (Original Scale)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("student_vs_ground_truth_validation.png")
    plt.show()

    # Ausgabe einiger Metriken
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    print("\nMetrics on Validation Set:")
    print(
        f"Student vs. Teacher: MAE = {mean_absolute_error(y_val_original[:, obs_feature_to_plot], predictions_original[:, obs_feature_to_plot]):.5f}, "
        f"MSE = {mean_squared_error(y_val_original[:, obs_feature_to_plot], predictions_original[:, obs_feature_to_plot]):.5f}")
    print(
        f"Student vs. Ground Truth: MAE = {mean_absolute_error(y_gt_val_original[:, obs_feature_to_plot], predictions_original[:, obs_feature_to_plot]):.5f}, "
        f"MSE = {mean_squared_error(y_gt_val_original[:, obs_feature_to_plot], predictions_original[:, obs_feature_to_plot]):.5f}")

    print("\nTraining process complete.")





