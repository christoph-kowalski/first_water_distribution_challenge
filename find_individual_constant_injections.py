import numpy as np
import copy
from env import WaterChlorinationEnv
from scenarios import load_scenario
from evaluation import evaluate
from control_policy import StableConstantPolicy


def find_best_individual_injections(scenario_id = 0, initial_rate = 12.5):

    with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
        num_injectors = len(env.action_space.low)
        best_injection_vector = np.full(num_injectors, initial_rate)
        initial_policy = StableConstantPolicy(env, best_injection_vector)
        initial_results = evaluate(initial_policy, env)
        best_score = initial_results["bound_violations"]

        print(f"Initial uniform vector: {best_injection_vector}")
        print(f"Initial 'bound_violations' score: {best_score:.4f}\n")

        search_range = np.linspace(0, 1000, 21)   # interval of allowed injection values
        num_passes = 3

        for i in range(num_passes):
            print(f"--- Starting Optimization Pass {i + 1}/{num_passes} ---")

            for injector_idx in range(num_injectors):
                print(f"  Optimizing Injector {injector_idx + 1}...")

                best_rate_for_this_injector = best_injection_vector[injector_idx]

                for test_rate in search_range:
                    temp_injection_vector = copy.deepcopy(best_injection_vector)
                    temp_injection_vector[injector_idx] = test_rate

                    policy = StableConstantPolicy(env, temp_injection_vector)
                    current_results = evaluate(policy, env)
                    current_score = current_results["bound_violations"]
                    # we try to minimize the bound violations, therefore find minimum
                    if current_score < best_score:
                        best_score = current_score
                        best_rate_for_this_injector = test_rate
                        print(
                            f"    New best score: {best_score:.4f} (with Injector {injector_idx + 1} at {test_rate:.2f})")

                best_injection_vector[injector_idx] = best_rate_for_this_injector

            print(
                f"\nEnd of Pass {i + 1}. Current best vector: {np.round(best_injection_vector, 2)}, Score: {best_score:.4f}\n")

    print("\n--- Individual Search Complete ---")
    print(f"Optimal injection vector: {np.round(best_injection_vector, 2)} with bound_violations score: {best_score:.4f}")

    return best_injection_vector, best_score


if __name__ == "__main__":
    initial_guess = 12.5
    optimal_vector, _ = find_best_individual_injections(scenario_id=10, initial_rate=initial_guess)