import numpy as np
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

from env import WaterChlorinationEnv
from scenarios import load_scenario
from evaluation import evaluate
from control_policy import ChlorinationControlPolicy
from tensorflow.keras.models import load_model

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
        delta=5.0,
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
        self.input_dim = 19 + self.num_pumps + 1  # 2 flow + 17 conc + injections + time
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

        for sensor_idx in range(2, 19):
            future_conc = pred[-3:-1, sensor_idx]
            if future_conc.min() < self.lower:
                for pump in self.routing.get(sensor_idx, []):
                    self.injection[pump] += 2 * self.delta
            elif future_conc.max() > self.upper:
                for pump in self.routing.get(sensor_idx, []):
                    self.injection[pump] -= self.delta

        self.injection = np.clip(
            self.injection,
            self.env.action_space.low,
            self.env.action_space.high
        )
        # This can be activated if the chlorine injection should be equal to the flow detected by the first sensor
        # self.injection[0] = obs[0]
        return np.array(self.injection, dtype=np.float32)


def search_best_delta(
        base_injection,
        routing_table,
        scaler_path,
        model_path,
        scenario_id=0,
        deltas=np.linspace(0.0, 1, 10)
):
    results = []
    with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
        for delta in deltas:
            policy = PredictiveLeakResponsePolicy(
                env=env,
                base_injection=base_injection,
                routing_table=routing_table,
                scaler_path=scaler_path,
                model_path=model_path,
                delta=delta
            )
            score = evaluate(policy, env)
            score = score["bound_violations"]
            results.append((delta, score))
            print(f"Delta {delta:.2f} -> Score: {score:.3f}")

    return results


def plot_results(results, output_path="delta_search_plot.png"):
    deltas, scores = zip(*results)
    plt.figure(figsize=(8, 4))
    plt.plot(deltas, scores, marker='o')
    plt.xlabel("Delta")
    plt.ylabel("Evaluation Score")
    plt.title("Delta Tuning Results")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    base_injection = [250, 12.5, 12.5, 12.5, 12.5]
    routing_table = {
        0:[0,4], 1:[0,1], 2:[2,4], 3:[0,3], 4:[0,4],
        5:[0,1], 6:[0,1], 7:[2,4], 8:[0,1], 9:[0,4],
        10:[0,4], 11:[0,2], 12:[0,2], 13:[0,4], 14:[0,4],
        15:[0,4], 16:[0,4],
    }

    scaler_path = "data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz"
    model_path = "chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5"

    results = search_best_delta(
        base_injection=base_injection,
        routing_table=routing_table,
        scaler_path=scaler_path,
        model_path=model_path,
        scenario_id=10
    )

    best_delta, best_score = min(results, key=lambda x: x[1])
    print(f"\nBest delta: {best_delta:.2f} with score {best_score:.3f}")
    plot_results(results, output_path="delta_search_plot_scenario_10.png")


