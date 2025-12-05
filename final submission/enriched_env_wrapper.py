import gymnasium as gym
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
import joblib
import sys

NUM_PREDICTION_STEPS = 15
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
NUM_TOTAL_INPUT_FEATURES = 1+ NUM_OBS_FEATURES + NUM_ACTION_FEATURES
LOOKBACK = 12

SCALER_PATH = 'data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz'
WORLD_MODEL_PATH = 'chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5'

CRITICAL_FEATURE_INDEX = 3
CRITICAL_THRESHOLD = 0.15
# ==============================================================================

class EnrichedStateWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, model_path, scaler_path):
        super().__init__(env)

        print("--- Initializing EnrichedStateWrapper (Engineered Features Version) ---")

        try:
            self.world_model = load_model(model_path,compile=False)
            self.scaler = joblib.load(scaler_path)
            print("World model and scaler loaded successfully.")
        except Exception as e:
            print(f"ERROR loading world model or scaler: {e}", file=sys.stderr)
            sys.exit(1)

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
        print(f"Original observation space shape: {self.original_obs_space.shape}")
        print(f"Engineered features added: {self.num_engineered_features}")
        print(f"Enriched observation space shape: {self.observation_space.shape}")

        self.history_buffer = deque(maxlen=LOOKBACK)
        self.step_counter = 0

    def _predict_and_engineer_features(self):
        if len(self.history_buffer) < LOOKBACK:
            return np.zeros(self.num_engineered_features, dtype=np.float32)

        history_array = np.array(self.history_buffer)
        scaled_history = self.scaler.transform(history_array)
        model_input = np.reshape(scaled_history, (1, LOOKBACK, NUM_TOTAL_INPUT_FEATURES))
        
        predicted_2d_obs = self.world_model.predict(model_input, verbose=0)[0]
        predicted_2d_obs = predicted_2d_obs[:, 1:NUM_OBS_FEATURES+1]

        # We especially focus on the mins here as they have a greater effect then the too high values
        future_mins = np.min(predicted_2d_obs, axis=0)

        x = np.arange(NUM_PREDICTION_STEPS)
        trends = np.array([np.polyfit(x, predicted_2d_obs[:, 1+i], 1)[0] for i in range(NUM_OBS_FEATURES)])
        
        critical_trajectory = predicted_2d_obs[:, CRITICAL_FEATURE_INDEX]
        below_threshold_indices = np.where(critical_trajectory < CRITICAL_THRESHOLD)[0]
        
        if len(below_threshold_indices) > 0:
            time_to_event = below_threshold_indices[0]
        else:
            time_to_event = NUM_PREDICTION_STEPS

        engineered_features = np.concatenate([
            future_mins,
            trends,
            np.array([time_to_event], dtype=np.float32)
        ])
        
        return engineered_features.astype(np.float32)

    def _create_enriched_obs(self, current_obs):
        engineered_features = self._predict_and_engineer_features()
        enriched_obs = np.concatenate([current_obs, engineered_features])
        return enriched_obs.astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.step_counter = 0

        self.history_buffer.clear()
        
        initial_action = np.zeros(self.action_space.shape)
        initial_history_item = np.concatenate([[0],obs, initial_action])
        
        for _ in range(LOOKBACK):
            self.history_buffer.append(initial_history_item)

        enriched_obs = self._create_enriched_obs(obs)
        return enriched_obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        history_item = np.concatenate([[self.step_counter], next_obs, action])
        self.history_buffer.append(history_item)
        self.step_counter += 1
        enriched_obs = self._create_enriched_obs(next_obs)

        return enriched_obs, reward, terminated, truncated, info
