# enriched_env_wrapper_pytorch.py

import gymnasium as gym
import numpy as np
import torch
from collections import deque
import joblib
import sys
import os

# Import the PyTorch model definition
from pytorch_model import LSTMPredictor

# --- CONFIGURATION (can be defined here or passed in) ---
NUM_PREDICTION_STEPS = 15
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES
LOOKBACK = 12
CRITICAL_FEATURE_INDEX = 2
CRITICAL_THRESHOLD = 0.15

class EnrichedStateWrapper(gym.Wrapper):
    """
    PyTorch-powered version of the state enrichment wrapper.
    It loads a PyTorch model (.pth) and performs predictions without
    conflicting with multiprocessing.
    """
    def __init__(self, env: gym.Env, model_path: str, scaler_path: str):
        super().__init__(env)

        print(f"--- Wrapper (PID: {os.getpid()}) Initializing PyTorch Version ---")
        
        # Use CPU for models in subprocesses to avoid GPU conflicts. It's safer.
        #self.device = torch.device("cpu")

        # --- Load the PyTorch World Model and Scaler ---
        try:
            # 1. Instantiate the model architecture
            self.world_model = LSTMPredictor()
            # 2. Load the saved weights (state_dict)
            # map_location is crucial for loading a GPU-trained model onto a CPU
            self.world_model.load_state_dict(torch.load(model_path, map_location=self.device))
            # 3. Move model to the selected device
            self.world_model.to(self.device)
            # 4. Set to evaluation mode (disables dropout, etc.) - VERY IMPORTANT!
            self.world_model.eval()
            
            self.scaler = joblib.load(scaler_path)
            print(f"Wrapper (PID: {os.getpid()}) loaded PyTorch model and scaler.")
        except Exception as e:
            print(f"ERROR loading PyTorch model or scaler: {e}", file=sys.stderr)
            sys.exit(1)

        # --- Observation space definition (remains the same) ---
        self.original_obs_space = env.observation_space
        original_low = self.original_obs_space.low
        original_high = self.original_obs_space.high
        
        mins_low = np.zeros(NUM_OBS_FEATURES, dtype=np.float32)
        mins_high = np.ones(NUM_OBS_FEATURES, dtype=np.float32)
        trends_low = np.full(NUM_OBS_FEATURES, -1.0, dtype=np.float32)
        trends_high = np.full(NUM_OBS_FEATURES, 1.0, dtype=np.float32)
        time_to_event_low = np.array([0], dtype=np.float32)
        time_to_event_high = np.array([NUM_PREDICTION_STEPS], dtype=np.float32)

        new_low = np.concatenate([original_low, mins_low, trends_low, time_to_event_low])
        new_high = np.concatenate([original_high, mins_high, trends_high, time_to_event_high])

        self.observation_space = gym.spaces.Box(low=new_low, high=new_high, dtype=np.float32)
        self.num_engineered_features = (NUM_OBS_FEATURES * 2) + 1
        
        # --- History Buffer ---
        self.history_buffer = deque(maxlen=LOOKBACK)

    def _predict_and_engineer_features(self):
        if len(self.history_buffer) < LOOKBACK:
            return np.zeros(self.num_engineered_features, dtype=np.float32)

        history_array = np.array(self.history_buffer, dtype=np.float32)
        scaled_history = self.scaler.transform(history_array)
        model_input = np.reshape(scaled_history, (1, LOOKBACK, NUM_TOTAL_INPUT_FEATURES))

        # --- PyTorch Prediction Logic ---
        # 1. Convert numpy array to torch tensor
        model_input_tensor = torch.from_numpy(model_input).float().to(self.device)

        # 2. Run prediction with gradients disabled for performance
        with torch.no_grad():
            prediction_tensor = self.world_model(model_input_tensor)

        # 3. Convert result back to a numpy array (moving to CPU if it was on GPU)
        predicted_2d_obs = prediction_tensor.cpu().numpy()[0] # [0] to unbatch

        # --- Feature engineering logic (remains the same) ---
        future_mins = np.min(predicted_2d_obs, axis=0)
        x_axis = np.arange(NUM_PREDICTION_STEPS)
        trends = np.array([np.polyfit(x_axis, predicted_2d_obs[:, i], 1)[0] for i in range(NUM_OBS_FEATURES)])
        critical_trajectory = predicted_2d_obs[:, CRITICAL_FEATURE_INDEX]
        below_threshold_indices = np.where(critical_trajectory < CRITICAL_THRESHOLD)[0]
        time_to_event = below_threshold_indices[0] if len(below_threshold_indices) > 0 else NUM_PREDICTION_STEPS
        
        engineered_features = np.concatenate([future_mins, trends, np.array([time_to_event], dtype=np.float32)])
        return engineered_features.astype(np.float32)

    def _create_enriched_obs(self, current_obs):
        import time 
        start = time.time()
        engineered_features = self._predict_and_engineer_features()
        print("Time taken: ", time.time()-start)
        return np.concatenate([current_obs.astype(np.float32), engineered_features])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.history_buffer.clear()
        initial_action = np.zeros(self.action_space.shape, dtype=np.float32)
        initial_history_item = np.concatenate([obs.astype(np.float32), initial_action])
        for _ in range(LOOKBACK):
            self.history_buffer.append(initial_history_item)
        return self._create_enriched_obs(obs), info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        history_item = np.concatenate([next_obs.astype(np.float32), action.astype(np.float32)])
        self.history_buffer.append(history_item)
        return self._create_enriched_obs(next_obs), reward, terminated, truncated, info
