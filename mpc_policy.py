import numpy as np
from scipy.optimize import minimize
from tensorflow.keras.models import load_model
from control_policy import ChlorinationControlPolicy

class MPCChlorinationPolicy(ChlorinationControlPolicy):
    def __init__(self, env, student_model, scaler, lookback=12, horizon=15,
                 target_cl_value=0.8, action_bounds=(0.0, 1.0)):
        super().__init__(env)
        self.model = student_model
        self.scaler = scaler
        self.lookback = lookback
        self.horizon = horizon
        self.history = []
        self.target_cl_value = target_cl_value
        self.lb, self.ub = action_bounds

    def compute_action(self, obs: np.ndarray) -> np.ndarray:
        # --- Step 1: Update internal history ---
        self.history.append(obs)
        if len(self.history) < self.lookback:
            return self._gym_action_space.sample()  # Not enough context

        # --- Step 2: Create input sequence for prediction ---
        obs_seq = np.array(self.history[-self.lookback:])
        dummy_input = np.zeros((self.lookback, 25))
        dummy_input[:, :19] = obs_seq
        scaled_input = self.scaler.transform(dummy_input)

        # --- Step 3: Define optimization function ---
        def objective(a_flat):
            a_seq = np.array(a_flat).reshape((self.horizon, 5))

            inputs = np.copy(scaled_input)
            inputs = inputs.tolist()

            predictions = []

            for t in range(self.horizon):

                window = inputs[-self.lookback:]
                window = np.array(window).reshape(1, self.lookback, 25)

                pred = self.model.predict(window, verbose=0)[0]
                predictions.append(pred[0])

                next_input = np.zeros(25)
                next_input[:19] = pred[0]
                next_input[19:24] = a_seq[t]
                next_input[24] = 0.0
                inputs.append(next_input)

            predictions = np.array(predictions)

            cl_index = 2
            cl_pred = predictions[:, cl_index]
            cl_error = np.mean((np.clip(cl_pred, 0.2, 0.4) - 0.3) ** 2)
            total_cl = np.sum(a_seq)

            cost = 5 * cl_error + 0.5 * total_cl

            print(f"Current MPC cost: {cost:.4f}")
            return cost

        # --- Step 4: Optimize over actions ---
        init_guess = np.full(self.horizon * 5, 0.5)
        bounds = [(self.lb, self.ub)] * len(init_guess)
        result = minimize(objective, init_guess, method="L-BFGS-B", bounds=bounds)

        if result.success:
            best_action = np.array(result.x).reshape((self.horizon, 5))[0]
        else:
            best_action = self._gym_action_space.sample()

        return best_action
