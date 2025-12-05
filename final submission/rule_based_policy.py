import joblib
import numpy as np
from tensorflow.keras.models import load_model

from control_policy import ChlorinationControlPolicy


class PredictiveLeakResponsePolicy(ChlorinationControlPolicy):
    def __init__(
        self,
        env,
        base_injection,
        routing_table,
        scaler_path,
        model_path,
        lower=0.2,
        upper=0.4,
        delta=0,
        history_length=12,
        predict_steps=15,
    ):
        self.env = env
        self.injection = np.array(base_injection, dtype=np.float32)
        self.routing = routing_table
        self.lower = lower
        self.upper = upper
        self.delta = delta
        self.num_pumps = len(base_injection)

        try:
            self.world_model = load_model(model_path, compile=False)
            self.scaler = joblib.load(scaler_path)
        except Exception as e:
            print("Model or scaler loading failed:", e)

        self.history_length = history_length
        self.predict_steps = predict_steps
        self.input_dim = 19 + self.num_pumps + 1  #
        self.obs_history = np.zeros((self.history_length, self.input_dim), dtype=np.float32)
        self.steps_seen = 0

    def compute_action(self, obs):
        flows = obs[0:2]
        concentrations = obs[2:]
        injections = self.injection
        current_features = np.concatenate([[self.steps_seen], flows, concentrations, injections])

        if self.steps_seen < self.history_length:
            self.obs_history[self.steps_seen] = current_features
            self.steps_seen += 1
        else:
            self.obs_history[:-1] = self.obs_history[1:]
            self.obs_history[-1] = current_features

        if self.steps_seen < self.history_length:
            return np.array(self.injection, dtype=np.float32)

        scaled_input = self.scaler.transform(self.obs_history.reshape(-1, self.input_dim))
        scaled_input = scaled_input.reshape(1, self.history_length, self.input_dim)

        pred = self.world_model.predict(scaled_input, verbose=0)[0]

        for sensor_idx in range(2,19):
            future_conc = pred[:, sensor_idx]
            if future_conc.min() < self.lower:
                for pump in self.routing.get(sensor_idx, []):
                    self.injection[pump] += self.delta
            elif future_conc.max() > self.upper:
                for pump in self.routing.get(sensor_idx, []):
                    self.injection[pump] -= self.delta

        self.injection = np.clip(
            self.injection,
            self.env.action_space.low,
            self.env.action_space.high
        )
        # With this the injection can be set equal to the flow which actually increases performance
        self.injection[0] = obs[0]
        return np.array(self.injection, dtype=np.float32)
