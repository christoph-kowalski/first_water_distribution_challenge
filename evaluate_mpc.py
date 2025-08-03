from scenarios import load_scenario
from env import WaterChlorinationEnv
from load_my_policy import load_policy
import matplotlib.pyplot as plt
import numpy as np

def run_mpc_evaluation(env, policy, scenario_id=0, save_plots=True, num_steps=288):
    obs, _ = env.reset()
    observations, chlorine_levels, actions, rewards, steps = [], [], [], [], []

    for step in range(num_steps):  # nur 1 Tag = 288 Schritte (5 min-Schritte)
        action = policy.compute_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        print(f"Step {step}: Action = {np.round(action, 3)}")

        observations.append(obs)
        chlorine_levels.append(obs[2])  # Chlor-Level, ggf. Index anpassen
        actions.append(action)
        rewards.append(reward)
        steps.append(step)

        if terminated or truncated:
            break

        obs = next_obs

    actions = np.array(actions)
    chlorine_levels = np.array(chlorine_levels)
    rewards = np.array(rewards)

    # --- Plots für deinen Report ---

    # Chlorine Levels Plot
    plt.figure(figsize=(15, 5))
    plt.plot(steps, chlorine_levels, label='Chlorine Level', color='blue')
    plt.axhline(0.2, color='green', linestyle='--', label='Min Safe Level')
    plt.axhline(0.4, color='orange', linestyle='--', label='Max Safe Level')
    plt.axhline(0.3, color='grey', linestyle=':', label='Target Level')
    plt.title('MPC Chlorine Levels (1 Day)')
    plt.xlabel('Timestep (5 min intervals)')
    plt.ylabel('Chlorine [mg/L]')
    plt.legend()
    plt.grid(True)
    if save_plots:
        plt.tight_layout()
        plt.savefig("mpc_chlorine_levels_1_day.png", dpi=300)
    plt.show()

    # Total Injection Plot
    plt.figure(figsize=(15, 5))
    plt.plot(steps, np.sum(actions, axis=1), color='red', label='Total Injection')
    plt.title('Total Chlorine Injection Over 1 Day')
    plt.xlabel('Timestep (5 min intervals)')
    plt.ylabel('Total Injection [mg/L]')
    plt.grid(True)
    if save_plots:
        plt.tight_layout()
        plt.savefig("mpc_total_injection_1_day.png", dpi=300)
    plt.show()

    # Per-Pump Injection Plot
    plt.figure(figsize=(15, 5))
    for i in range(actions.shape[1]):
        plt.plot(steps, actions[:, i], label=f'Pump {i+1}')
    plt.title('Chlorine Injection per Pump (1 Day)')
    plt.xlabel('Timestep (5 min intervals)')
    plt.ylabel('Injection [mg/L]')
    plt.legend()
    plt.grid(True)
    if save_plots:
        plt.tight_layout()
        plt.savefig("mpc_per_pump_injection_1_day.png", dpi=300)
    plt.show()

    # Summary print
    print(f"\n--- Evaluation Summary (Scenario {scenario_id}, 1 Day) ---")
    print(f"Total steps: {step+1}")
    print(f"Total reward: {np.sum(rewards):.2f}")
    print(f"Mean chlorine level: {np.mean(chlorine_levels):.3f} mg/L")
    print(f"% steps in safe range: {(np.mean((chlorine_levels >= 0.2) & (chlorine_levels <= 0.4)) * 100):.1f}%")

    return {
        "steps": step+1,
        "total_reward": np.sum(rewards),
        "mean_chlorine": np.mean(chlorine_levels),
        "safe_fraction": np.mean((chlorine_levels >= 0.2) & (chlorine_levels <= 0.4))
    }

# --- Run quick evaluation for 1 day ---
scenario_id = 0
with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
    policy = load_policy(env)
    results = run_mpc_evaluation(env, policy, scenario_id=scenario_id)
