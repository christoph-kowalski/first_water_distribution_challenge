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

DATA_DIR = "./train_data_100/parallel"
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
EPISODE_LENGTH = 864

NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES + 1
NUM_TARGET_FEATURES = NUM_OBS_FEATURES

LOOKBACK = 12
HORIZON = 15
LSTM_UNITS_1 = 256
LSTM_UNITS_2 = 128
DENSE_UNITS = 64
DROPOUT_RATE = 0.2
EPOCHS = 100
BATCH_SIZE = 128

SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz'
BEST_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_biLSTM_big_net_new.h5'


def load_and_restructure_data(directory, file_list):

    all_data_list = []
    print(f"Loading and restructuring data from {len(file_list)} files...")
    for file_name in file_list:
        file_path = os.path.join(directory, file_name)
        try:
            with np.load(file_path) as data_file:
                obs_arrays = [data_file[f'obs_{i}'] for i in range(NUM_OBS_FEATURES)]
                obs_stack = np.stack(obs_arrays, axis=1)

                action_arrays = [data_file[f'action_{i}'] for i in range(NUM_ACTION_FEATURES)]
                action_stack = np.stack(action_arrays, axis=1)

                step_array = data_file['step'].reshape(-1, 1)

                combined_features = np.concatenate([obs_stack, action_stack, step_array], axis=1)
                all_data_list.append(combined_features)
        except (KeyError, FileNotFoundError) as e:
            print(f"Error processing file {file_path}: {e}")
            print("Please ensure all files have the correct format and keys.")
            sys.exit(1)

    return np.concatenate(all_data_list, axis=0)


def create_episodic_sequences(data, lookback, horizon, episode_len):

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

        num_sequences_in_episode = episode_len - lookback - horizon + 1

        for j in range(num_sequences_in_episode):
            input_end = j + lookback
            X = episode_data[j:input_end, :]  # All features (obs + actions)

            target_start = input_end
            target_end = target_start + horizon
            y = episode_data[target_start:target_end, :NUM_TARGET_FEATURES]  # Only obs features
            if target_end > len(episode_data):
                continue

            all_X.append(X)
            all_y.append(y)

    return np.array(all_X), np.array(all_y)


if __name__ == "__main__":

    if not os.path.isdir(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Please create this directory and place your .npz data files inside.")
        sys.exit(1)

    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]

    if not npz_files:
        print(f"Error: No .npz files found in the directory '{DATA_DIR}'.")
        print("The script cannot continue without data.")
        sys.exit(1)

    print(f"Found {len(npz_files)} data file(s). Proceeding with training.")
    full_dataset = load_and_restructure_data(DATA_DIR, npz_files)

    print(f"Shape of the restructured full dataset: {full_dataset.shape}")
    assert full_dataset.shape[1] == NUM_TOTAL_INPUT_FEATURES, "Feature dimension mismatch after loading."

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_dataset = scaler.fit_transform(full_dataset)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Data scaled and scaler saved to '{SCALER_PATH}'")

    X, y = create_episodic_sequences(scaled_dataset, LOOKBACK, HORIZON, EPISODE_LENGTH)
    print(f"Shape of X (input sequences): {X.shape}")
    print(f"Shape of y (target values): {y.shape}")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape},   y_val shape: {y_val.shape}")

    print("\n Building the LSTM Model ---")
    model = Sequential([
        Input(shape=(LOOKBACK, NUM_TOTAL_INPUT_FEATURES)),  # Input includes obs + actions
        Bidirectional(LSTM(units=LSTM_UNITS_1, return_sequences=True)),
        Dropout(DROPOUT_RATE),
        Bidirectional(LSTM(units=LSTM_UNITS_2)),
        Dropout(DROPOUT_RATE),
        Dense(units=DENSE_UNITS, activation='relu'),
        Dense(units=HORIZON * NUM_TARGET_FEATURES),  # Output predicts only obs
        tf.keras.layers.Reshape((HORIZON, NUM_TARGET_FEATURES))
    ])
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
    model.summary()

    print("\nTraining the Model ---")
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
    print("\nEvaluating and Visualizing Results ---")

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

    obs_feature_to_plot = 3
    time_range_to_plot = 200

    plt.figure(figsize=(15, 7))
    plt.plot(y_val_original[:time_range_to_plot, obs_feature_to_plot], label='True Value', color='blue', marker='.')
    plt.plot(predictions_original[:time_range_to_plot, obs_feature_to_plot], label='Predicted Value', color='red',
             linestyle='--')
    plt.title(f'Prediction vs. True Value (Obs Feature {obs_feature_to_plot})')
    plt.xlabel(f'Sample index in validation set')
    plt.ylabel('Observation Value (Original Scale)')
    plt.legend()
    plt.grid(True)
    plt.savefig("true_vs_predicted_l12_h15steps_big_net.png")

    print("\nTraining process complete.")
    print(f"Best model saved to '{BEST_MODEL_PATH}'")
    print(f"Scaler saved to '{SCALER_PATH}'")
