# enriched_env_wrapper.py

import gymnasium as gym # Note: SB3 uses Gymnasium, not the old 'gym'
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
import joblib
import os
import sys

# ==============================================================================
#  CONFIGURATION (MUST match the settings used for training the LSTM)
# ==============================================================================
NUM_PREDICTION_STEPS = 15
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES
LOOKBACK = 12
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_bidirectional_net_new.gz'
WORLD_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_bidirectional_net_new.h5'
# ==============================================================================

class EnrichedStateWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        
        print("--- Initializing EnrichedStateWrapper ---")
        
        # --- Load the World Model and Scaler ---
        try:
            self.world_model = load_model(WORLD_MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            print("World model and scaler loaded successfully.")
        except Exception as e:
            print(f"ERROR loading world model or scaler: {e}", file=sys.stderr)
            sys.exit(1)

        # --- Define the new, larger observation space ---
        # Assuming your base environment uses Box spaces.
        self.original_obs_space = env.observation_space
        low = self.original_obs_space.low
        high = self.original_obs_space.high
        
        num_predicted_features = NUM_PREDICTION_STEPS * NUM_OBS_FEATURES
        # The predicted observations are scaled [0, 1]
        predicted_obs_low = np.zeros(num_predicted_features, dtype=np.float32)
        predicted_obs_high = np.ones(num_predicted_features, dtype=np.float32)

        # New space: [original_obs, predicted_obs]
        new_low = np.concatenate([low, predicted_obs_low])
        new_high = np.concatenate([high, predicted_obs_high])
        
        self.observation_space = gym.spaces.Box(low=new_low, high=new_high, dtype=np.float32)
        print(f"Enriched observation space shape: {self.observation_space.shape}")

        # --- History Buffer ---
        self.history_buffer = deque(maxlen=LOOKBACK)
        self.last_action = np.zeros(self.action_space.shape)

    def _predict_future_obs(self):
        if len(self.history_buffer) < LOOKBACK:
            return np.zeros(NUM_PREDICTION_STEPS * NUM_OBS_FEATURES, dtype=np.float32)

        history_array = np.array(self.history_buffer)
        scaled_history = self.scaler.transform(history_array)
        model_input = np.reshape(scaled_history, (1, LOOKBACK, NUM_TOTAL_INPUT_FEATURES))
        
        predicted_2d_obs = self.world_model.predict(model_input, verbose=0)[0]
        #print(predicted_2d_obs)
        sliced_prediction = predicted_2d_obs[0:NUM_PREDICTION_STEPS]
        flattened_prediction = sliced_prediction.flatten() 
        return flattened_prediction.astype(np.float32)

    def _create_enriched_obs(self, current_obs):
        predicted_future_obs = self._predict_future_obs()
        enriched_obs = np.concatenate([current_obs, predicted_future_obs])
        return enriched_obs.astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        self.history_buffer.clear()
        self.last_action = np.zeros(self.action_space.shape)
        
        # Populate history with the initial state (assuming action=0 led to it)
        initial_history_item = np.concatenate([obs, self.last_action])
        self.history_buffer.append(initial_history_item)
        
        enriched_obs = self._create_enriched_obs(obs)
        return enriched_obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update history with the NEW obs and the action that caused it
        history_item = np.concatenate([next_obs, action])
        self.history_buffer.append(history_item)
        
        enriched_obs = self._create_enriched_obs(next_obs)
        
        return enriched_obs, reward, terminated, truncated, info
