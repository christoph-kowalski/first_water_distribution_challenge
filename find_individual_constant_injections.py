import numpy as np
import copy
from env import WaterChlorinationEnv
from scenarios import load_scenario
from evaluation import evaluate
from control_policy import StableConstantPolicy


def find_best_individual_injections(scenario_id: int = 0, initial_rate: float = 150.0):
    """
    Performs an iterative search to find a good set of individual injection rates
    by MAXIMIZING the "bound_violations" score from the evaluation results.
    (A higher score, closer to 0, is better).

    Args:
        scenario_id: The scenario to optimize for.
        initial_rate: A starting guess for the injection rate for all sources.
    """
    print("--- Starting Step 1 (Revised): Finding Best Individual Injection Rates ---")
    print("Optimization Objective: Maximize 'bound_violations' score (closer to 0 is better).")

    with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
        num_injectors = len(env.action_space.low)

        # 1. Initialize with a starting guess
        best_injection_vector = np.full(num_injectors, initial_rate)

        # Evaluate this initial baseline policy
        initial_policy = StableConstantPolicy(env, best_injection_vector)
        # The evaluate function returns a dictionary
        initial_results = evaluate(initial_policy, env)
        best_score = initial_results["bound_violations"]

        print(f"Initial uniform vector: {best_injection_vector}")
        print(f"Initial 'bound_violations' score: {best_score:.4f}\n")

        # Define the search space for each individual injector
        search_range = np.linspace(0, 1000, 21)  # Test 21 values from 0 to 1000

        # 2. Set the number of iterative passes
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
                    # Get the dictionary from the evaluation
                    current_results = evaluate(policy, env)
                    current_score = current_results["bound_violations"]

                    # We want to MAXIMIZE the score (bring it closer to 0 from the negative side)
                    if current_score < best_score:
                        best_score = current_score
                        best_rate_for_this_injector = test_rate
                        print(
                            f"    New best score: {best_score:.4f} (with Injector {injector_idx + 1} at {test_rate:.2f})")

                best_injection_vector[injector_idx] = best_rate_for_this_injector

            print(
                f"\nEnd of Pass {i + 1}. Current best vector: {np.round(best_injection_vector, 2)}, Score: {best_score:.4f}\n")

    print("\n--- Individual Search Complete ---")
    print(f"Final optimal injection vector: {np.round(best_injection_vector, 2)}")
    print(f"Final 'bound_violations' score: {best_score:.4f}")

    return best_injection_vector, best_score


if __name__ == "__main__":
    # Start with a reasonable guess. Running a simple uniform search first can give a good value.
    initial_guess = 50.0

    # Run the iterative search
    optimal_vector, _ = find_best_individual_injections(scenario_id=10, initial_rate=initial_guess)