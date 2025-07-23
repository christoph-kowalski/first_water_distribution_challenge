# pytorch_model.py

import torch
import torch.nn as nn

# --- Model Parameters (must match your training script) ---
# These parameters define the architecture of the model you trained.
NUM_TOTAL_INPUT_FEATURES = 24 # 19 obs + 5 actions
NUM_TARGET_FEATURES = 19
HORIZON = 15
LSTM_UNITS_1 = 256
LSTM_UNITS_2 = 128
DENSE_UNITS = 64
DROPOUT_RATE = 0.2

class LSTMPredictor(nn.Module):
    """
    This is the PyTorch architecture for your world model.
    It must be identical to the one used for training.
    """
    def __init__(self):
        super(LSTMPredictor, self).__init__()
        self.lstm1 = nn.LSTM(input_size=NUM_TOTAL_INPUT_FEATURES, hidden_size=LSTM_UNITS_1,
                             num_layers=1, batch_first=True, bidirectional=False)
        self.dropout1 = nn.Dropout(DROPOUT_RATE)
        self.lstm2 = nn.LSTM(input_size=LSTM_UNITS_1, hidden_size=LSTM_UNITS_2,
                             num_layers=1, batch_first=True, bidirectional=False)
        self.dropout2 = nn.Dropout(DROPOUT_RATE)
        # We take the final hidden state of the sequence from the last LSTM layer
        self.dense1 = nn.Linear(LSTM_UNITS_2, DENSE_UNITS)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(DENSE_UNITS, HORIZON * NUM_TARGET_FEATURES)

    def forward(self, x):
        # x shape: (batch_size, lookback, features)
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        # Take the output of the last time step for the dense layers
        x = self.dropout2(x[:, -1, :])
        x = self.dense1(x)
        x = self.relu(x)
        x = self.dense2(x)
        # Reshape to (batch_size, horizon, features)
        x = x.view(-1, HORIZON, NUM_TARGET_FEATURES)
        return x
