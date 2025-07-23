# ==============================================================================
#  COMPLETE SCRIPT FOR EPISODIC LSTM TRAINING (PYTORCH VERSION)
# ==============================================================================
#
#  This script is a PyTorch conversion of the original Keras/TensorFlow
#  script. It trains an identical LSTM model on the same data structure.
#
# ==============================================================================

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

# ==============================================================================
#  CONFIGURATION (Identical to Keras version)
# ==============================================================================
# --- Data Structure Parameters ---
DATA_DIR = "./train_data_100/parallel"
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
EPISODE_LENGTH = 864
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES
NUM_TARGET_FEATURES = NUM_OBS_FEATURES

# --- Model & Training Parameters ---
LOOKBACK = 12
HORIZON = 15
LSTM_UNITS_1 = 256
LSTM_UNITS_2 = 128
DENSE_UNITS = 64
DROPOUT_RATE = 0.2
EPOCHS = 100
BATCH_SIZE = 128
LEARNING_RATE = 0.001 # Adam's default, can be tuned

# --- File Paths ---
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_big_net_new_pytorch.gz'
BEST_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_big_net_new_pytorch.pth' # .pth for PyTorch

# ==============================================================================
#  HELPER FUNCTIONS (Unchanged, they use NumPy/sklearn)
# ==============================================================================

def load_and_restructure_data(directory, file_list):
    """Loads and restructures data. This function is framework-agnostic."""
    all_data_list = []
    print(f"Loading and restructuring data from {len(file_list)} files...")
    for file_name in file_list:
        file_path = os.path.join(directory, file_name)
        with np.load(file_path) as data_file:
            obs_stack = np.stack([data_file[f'obs_{i}'] for i in range(NUM_OBS_FEATURES)], axis=1)
            action_stack = np.stack([data_file[f'action_{i}'] for i in range(NUM_ACTION_FEATURES)], axis=1)
            all_data_list.append(np.concatenate([obs_stack, action_stack], axis=1))
    return np.concatenate(all_data_list, axis=0)

def create_episodic_sequences(data, lookback, horizon, episode_len):
    """Creates sequences, respecting episode boundaries. Framework-agnostic."""
    all_X, all_y = [], []
    num_episodes = len(data) // episode_len
    print(f"Creating sequences for {num_episodes} episodes...")
    for i in range(num_episodes):
        episode_data = data[i * episode_len : (i + 1) * episode_len]
        num_sequences = len(episode_data) - lookback - horizon + 1
        for j in range(num_sequences):
            input_end = j + lookback
            target_end = input_end + horizon
            all_X.append(episode_data[j:input_end, :])
            all_y.append(episode_data[input_end:target_end, :NUM_TARGET_FEATURES])
    return np.array(all_X, dtype=np.float32), np.array(all_y, dtype=np.float32)

# ==============================================================================
#  PYTORCH MODEL DEFINITION
# ==============================================================================

class LSTMPredictor(nn.Module):
    def __init__(self):
        super(LSTMPredictor, self).__init__()
        self.lstm1 = nn.LSTM(input_size=NUM_TOTAL_INPUT_FEATURES, hidden_size=LSTM_UNITS_1,
                             num_layers=1, batch_first=True, bidirectional=False)
        self.dropout1 = nn.Dropout(DROPOUT_RATE)
        # Input to second LSTM is output of first: LSTM_UNITS_1 * 2 because it's bidirectional
        self.lstm2 = nn.LSTM(input_size=LSTM_UNITS_1, hidden_size=LSTM_UNITS_2,
                             num_layers=1, batch_first=True, bidirectional=False)
        self.dropout2 = nn.Dropout(DROPOUT_RATE)
        self.dense1 = nn.Linear(LSTM_UNITS_2, DENSE_UNITS)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(DENSE_UNITS, HORIZON * NUM_TARGET_FEATURES)

    def forward(self, x):
        # x shape: (batch_size, lookback, features)
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        # We only need the output of the last time step from the LSTM for the dense layers
        # In Keras, LSTM by default returns only the last output, but here we get the full sequence.
        # We need to take the final hidden state of the sequence.
        x = self.dropout2(x[:, -1, :]) # Taking the last time step's output
        x = self.dense1(x)
        x = self.relu(x)
        x = self.dense2(x)
        # Reshape the output to match the target shape (batch_size, horizon, features)
        x = x.view(-1, HORIZON, NUM_TARGET_FEATURES)
        return x

# ==============================================================================
#  MAIN EXECUTION SCRIPT
# ==============================================================================

if __name__ == "__main__":
    
    # Set device (use GPU if available)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # --- STEPS 1-3: DATA LOADING, PREPROCESSING, SPLITTING (Largely unchanged) ---
    print("\n--- Step 1: Loading User-Provided Data ---")
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    if not npz_files:
        print(f"Error: No .npz files found in '{DATA_DIR}'.")
        sys.exit(1)
    full_dataset = load_and_restructure_data(DATA_DIR, npz_files)

    print("\n--- Step 2: Preprocessing Data ---")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_dataset = scaler.fit_transform(full_dataset)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Data scaled and scaler saved to '{SCALER_PATH}'")

    X, y = create_episodic_sequences(scaled_dataset, LOOKBACK, HORIZON, EPISODE_LENGTH)
    print(f"Shape of X: {X.shape}, Shape of y: {y.shape}")

    print("\n--- Step 3: Splitting Data ---")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    # --- STEP 4: CREATE PYTORCH DATALOADERS ---
    print("\n--- Step 4: Creating PyTorch DataLoaders ---")
    # Convert numpy arrays to torch tensors
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    # Create DataLoaders for batching
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Created {len(train_loader)} training batches and {len(val_loader)} validation batches.")

    # --- STEP 5: INITIALIZE MODEL, LOSS, AND OPTIMIZER ---
    print("\n--- Step 5: Initializing Model, Loss, and Optimizer ---")
    model = LSTMPredictor().to(DEVICE)
    loss_function = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(model)

    # --- STEP 6: MANUAL TRAINING LOOP ---
    print("\n--- Step 6: Training the Model ---")
    best_val_loss = float('inf')
    early_stop_counter = 0
    patience = 10
    history = {'loss': [], 'val_loss': []}

    for epoch in range(EPOCHS):
        model.train()  # Set model to training mode
        total_train_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()         # Clear old gradients
            prediction = model(batch_X)   # Forward pass
            loss = loss_function(prediction, batch_y) # Calculate loss
            loss.backward()               # Backward pass (compute gradients)
            optimizer.step()              # Update weights
            
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        history['loss'].append(avg_train_loss)

        # --- Validation Phase ---
        model.eval()  # Set model to evaluation mode
        total_val_loss = 0
        with torch.no_grad():  # Disable gradient calculation for validation
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                prediction = model(batch_X)
                loss = loss_function(prediction, batch_y)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

        # --- Model Checkpoint & Early Stopping Logic ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> New best model saved to {BEST_MODEL_PATH} (Val Loss: {best_val_loss:.6f})")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"  -> Early stopping triggered after {patience} epochs with no improvement.")
                break

    # --- STEP 7: EVALUATE AND VISUALIZE ---
    print("\n--- Step 7: Evaluating and Visualizing Results ---")
    
    plt.figure(figsize=(12, 6))
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss Over Epochs')
    plt.ylabel('Loss (MSE)')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()

    print("Loading best model for final evaluation...")
    best_model = LSTMPredictor().to(DEVICE)
    best_model.load_state_dict(torch.load(BEST_MODEL_PATH))
    best_model.eval()

    with torch.no_grad():
        # Predict on the entire validation set
        X_val_tensor = torch.from_numpy(X_val).to(DEVICE)
        predictions_scaled_tensor = best_model(X_val_tensor)
        # Move tensor to CPU and convert to numpy for sklearn and plotting
        predictions_scaled = predictions_scaled_tensor.cpu().numpy()

    # Inverse transform predictions and true values (same logic as before)
    dummy_predictions = np.zeros((len(predictions_scaled), NUM_TOTAL_INPUT_FEATURES))
    dummy_predictions[:, :NUM_TARGET_FEATURES] = predictions_scaled.reshape(-1, NUM_TARGET_FEATURES)
    predictions_original = scaler.inverse_transform(dummy_predictions)[:, :NUM_TARGET_FEATURES]

    dummy_y_val = np.zeros((len(y_val), NUM_TOTAL_INPUT_FEATURES))
    dummy_y_val[:, :NUM_TARGET_FEATURES] = y_val.reshape(-1, NUM_TARGET_FEATURES)
    y_val_original = scaler.inverse_transform(dummy_y_val)[:, :NUM_TARGET_FEATURES]

    obs_feature_to_plot = 0
    time_range_to_plot = 200
    
    plt.figure(figsize=(15, 7))
    # Reshape for plotting since we have horizon > 1
    true_values_to_plot = y_val_original.reshape(-1, HORIZON, NUM_TARGET_FEATURES)
    pred_values_to_plot = predictions_original.reshape(-1, HORIZON, NUM_TARGET_FEATURES)

    # Plot the first step of the horizon prediction
    plt.plot(true_values_to_plot[:time_range_to_plot, 0, obs_feature_to_plot], label='True Value (t+1)', color='blue', marker='.')
    plt.plot(pred_values_to_plot[:time_range_to_plot, 0, obs_feature_to_plot], label='Predicted Value (t+1)', color='red', linestyle='--')
    plt.title(f'Prediction vs. True Value (Obs Feature {obs_feature_to_plot}, Horizon Step 1)')
    plt.xlabel('Sample index in validation set')
    plt.ylabel('Observation Value (Original Scale)')
    plt.legend()
    plt.grid(True)
    plt.savefig("true_vs_predicted_l12_h15steps_bidirectional_net_pytorch.png")

    print("\nTraining process complete.")
    print(f"Best PyTorch model saved to '{BEST_MODEL_PATH}'")
    print(f"Scaler saved to '{SCALER_PATH}'")
