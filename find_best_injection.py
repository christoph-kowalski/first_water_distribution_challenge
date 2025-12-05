import numpy as np
from env import WaterChlorinationEnv
from scenarios import load_scenario
from evaluation import evaluate
# Make sure to import our new policy from the correct file
from control_policy import StableConstantPolicy


def find_best_stable_injection(scenario_id: int = 0):
    print("Step 1: Finding Best Stable Injection Rate")
    test_rates = np.linspace(0, 250, 21)
    best_rate = None
    best_score = -np.inf
    results = {}

    # Load environment only once to save time
    with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
        num_injection_points = len(env.action_space.low)

        for rate in test_rates:
            print(f"Testing injection rate: {rate:.2f} mg/s on all sources...")
            injection_vector = np.full(num_injection_points, rate)
            policy = StableConstantPolicy(env, injection_rates=injection_vector)
            total_reward = evaluate(policy, env)  # One episode is one full simulation

            results[rate] = total_reward["bound_violations"]
            # only want to minimize bound violations
            if total_reward["bound_violations"] < best_score:
                best_score = total_reward["bound_violations"]
                best_rate = rate
            print(total_reward["bound_violations"])

    print(f"Best stable injection rate: {best_rate:.2f} mg/s")
    print(f"Best score achieved: {best_score:.4f}")

    return best_rate, best_score


if __name__ == "__main__":
    # Run the search on a standard scenario (e.g., scenario 0)
    best_injection_rate, _ = find_best_stable_injection(scenario_id=10)