import gymnasium as gym
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
import joblib
import sys

# ==============================================================================
#  CONFIGURATION
# ==============================================================================
# --- Model & Data Settings (MUST match LSTM training) ---
NUM_PREDICTION_STEPS = 15
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES
LOOKBACK = 12
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_big_net_new.gz'
WORLD_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_big_net_new.h5'

# --- Engineered Feature Settings ---
# You must define which feature to monitor and its critical threshold.
# For example, if the average chlorine concentration is the 3rd feature in your observation:
CRITICAL_FEATURE_INDEX = 2
# The threshold is in the SCALED domain (0 to 1). If your ideal Cl2 is 0.3,
# and your scaler maps [0, 1] to a range of [0, 1.5] mg/L, then a threshold of
# 0.2 mg/L would be 0.2 / 1.5 = 0.133.
# Let's assume a scaled threshold for this example.
CRITICAL_THRESHOLD = 0.15
# ==============================================================================

class EnrichedStateWrapper(gym.Wrapper):
    """
    Wraps a Gym environment to enrich the observation space with a summary of
    predicted future states from a world model (LSTM).

    This wrapper implements "Strategy 2: Engineered Future Features". Instead of
    appending the entire raw future trajectory, it computes and appends:
    1.  Future Minimums: The predicted minimum value for each feature over the horizon.
    2.  Future Trends: The predicted slope (trend) for each feature.
    3.  Time to Critical Event: The number of steps until a key feature drops
        below a critical threshold.
    """
    def __init__(self, env: gym.Env, model_path, scaler_path):
        super().__init__(env)

        print("--- Initializing EnrichedStateWrapper (Engineered Features Version) ---")

        # --- Load the World Model and Scaler ---
        try:
            self.world_model = load_model(model_path,compile=False)
            self.scaler = joblib.load(scaler_path)
            print("World model and scaler loaded successfully.")
        except Exception as e:
            print(f"ERROR loading world model or scaler: {e}", file=sys.stderr)
            sys.exit(1)

        # --- Define the new, enriched observation space ---
        self.original_obs_space = env.observation_space
        original_low = self.original_obs_space.low
        original_high = self.original_obs_space.high

        # 1. Future Minimums (one per feature)
        # These are scaled values, so their range is [0, 1].
        mins_low = np.zeros(NUM_OBS_FEATURES, dtype=np.float32)
        mins_high = np.ones(NUM_OBS_FEATURES, dtype=np.float32)

        # 2. Future Trends (one per feature)
        # The slope can be negative or positive. [-1, 1] is a safe bound for scaled data.
        trends_low = np.full(NUM_OBS_FEATURES, -1.0, dtype=np.float32)
        trends_high = np.full(NUM_OBS_FEATURES, 1.0, dtype=np.float32)

        # 3. Time to Critical Event (single scalar value)
        # Ranges from 0 (immediate) to NUM_PREDICTION_STEPS (never happens).
        time_to_event_low = np.array([0], dtype=np.float32)
        time_to_event_high = np.array([NUM_PREDICTION_STEPS], dtype=np.float32)

        # New space: [original_obs, future_mins, future_trends, time_to_event]
        new_low = np.concatenate([original_low, mins_low, trends_low, time_to_event_low])
        new_high = np.concatenate([original_high, mins_high, trends_high, time_to_event_high])

        self.observation_space = gym.spaces.Box(low=new_low, high=new_high, dtype=np.float32)
        
        self.num_engineered_features = (NUM_OBS_FEATURES * 2) + 1
        print(f"Original observation space shape: {self.original_obs_space.shape}")
        print(f"Engineered features added: {self.num_engineered_features}")
        print(f"Enriched observation space shape: {self.observation_space.shape}")

        # --- History Buffer ---
        self.history_buffer = deque(maxlen=LOOKBACK)
        # We no longer need self.last_action as we get action from the step function

    def _predict_and_engineer_features(self):
        """
        Runs the world model and processes its output into high-level features.
        """
        if len(self.history_buffer) < LOOKBACK:
            # Not enough history to predict, return zeros for the engineered features.
            return np.zeros(self.num_engineered_features, dtype=np.float32)

        # --- Step 1: Get raw prediction from LSTM ---
        history_array = np.array(self.history_buffer)
        scaled_history = self.scaler.transform(history_array)
        model_input = np.reshape(scaled_history, (1, LOOKBACK, NUM_TOTAL_INPUT_FEATURES))
        
        # predicted_2d_obs has shape (NUM_PREDICTION_STEPS, NUM_OBS_FEATURES)
        predicted_2d_obs = self.world_model.predict(model_input, verbose=0)[0]
        # Make sure we only use the observation features part of the prediction if model predicts both
        predicted_2d_obs = predicted_2d_obs[:, :NUM_OBS_FEATURES]

        # --- Step 2: Engineer features from the prediction ---
        
        # Feature 1: Future Minimums (shape: NUM_OBS_FEATURES)
        future_mins = np.min(predicted_2d_obs, axis=0)

        # Feature 2: Future Trends (shape: NUM_OBS_FEATURES)
        x = np.arange(NUM_PREDICTION_STEPS)
        # Using a list comprehension for a clean, vectorized-like calculation of slopes
        trends = np.array([np.polyfit(x, predicted_2d_obs[:, i], 1)[0] for i in range(NUM_OBS_FEATURES)])
        
        # Feature 3: Time to Critical Event (shape: 1)
        critical_trajectory = predicted_2d_obs[:, CRITICAL_FEATURE_INDEX]
        below_threshold_indices = np.where(critical_trajectory < CRITICAL_THRESHOLD)[0]
        
        if len(below_threshold_indices) > 0:
            time_to_event = below_threshold_indices[0] # First time it crosses
        else:
            time_to_event = NUM_PREDICTION_STEPS # Never crosses

        # --- Step 3: Combine engineered features into a single vector ---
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

        self.history_buffer.clear()
        
        # Populate history with a neutral starting action
        initial_action = np.zeros(self.action_space.shape)
        initial_history_item = np.concatenate([obs, initial_action])
        
        # Pre-fill the buffer to ensure it has LOOKBACK items for the first prediction
        for _ in range(LOOKBACK):
            self.history_buffer.append(initial_history_item)

        enriched_obs = self._create_enriched_obs(obs)
        return enriched_obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        # Update history with the NEW observation and the action that was taken
        history_item = np.concatenate([next_obs, action])
        self.history_buffer.append(history_item)

        enriched_obs = self._create_enriched_obs(next_obs)

        return enriched_obs, reward, terminated, truncated, info
