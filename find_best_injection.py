import numpy as np
from env import WaterChlorinationEnv
from scenarios import load_scenario
from evaluation import evaluate
# Make sure to import our new policy from the correct file
from control_policy import StableConstantPolicy


def find_best_stable_injection(scenario_id: int = 0):
    """
    Performs a grid search to find the best stable injection rate.

    Args:
        scenario_id: The scenario to run the evaluation on. It's important to test
                     on a scenario *without* major events like leakages for this step.
    """
    print("--- Starting Step 1: Finding Best Stable Injection Rate ---")

    # Define the range of injection values to test.
    # The action space seems to be in mg/s. Let's test a reasonable range.
    # Format: [Source1, Source2, Source3, Source4, Source5]
    # For simplicity, we'll apply the same rate to all 5 sources.
    test_rates = np.linspace(0, 250, 21)  # Test 21 values from 0 to 1000 (0, 50, 100, ...)

    best_rate = None
    best_score = -np.inf  # We want to maximize the reward, so start with negative infinity

    results = {}

    # Load the environment once
    with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
        # The number of injection points
        num_injection_points = len(env.action_space.low)

        for rate in test_rates:
            print(f"Testing injection rate: {rate:.2f} mg/s on all sources...")

            # Create a constant injection vector
            injection_vector = np.full(num_injection_points, rate)

            # Create the policy with the current test rate
            policy = StableConstantPolicy(env, injection_rates=injection_vector)

            # Evaluate the policy
            # We run the evaluation multiple times (e.g., 3) for a more stable result
            # and average the scores, though for a deterministic policy one run is fine.
            total_reward = evaluate(policy, env)  # One episode is one full simulation

            results[rate] = total_reward["bound_violations"]
            #print(f"  -> Total Reward: {total_reward:.4f}")

            if total_reward["bound_violations"] < best_score:
                best_score = total_reward["bound_violations"]
                best_rate = rate
            print(total_reward["bound_violations"])

    print("\n--- Search Complete ---")
    print(f"Best stable injection rate: {best_rate:.2f} mg/s")
    print(f"Best score achieved: {best_score:.4f}")

    # You can also plot the results to see the performance curve
    # import matplotlib.pyplot as plt
    # plt.plot(list(results.keys()), list(results.values()))
    # plt.xlabel("Injection Rate (mg/s)")
    # plt.ylabel("Total Reward")
    # plt.title("Performance of Stable Injection Rates")
    # plt.grid(True)
    # plt.show()

    return best_rate, best_score


if __name__ == "__main__":
    # Run the search on a standard scenario (e.g., scenario 0)
    best_injection_rate, _ = find_best_stable_injection(scenario_id=10)