import gymnasium as gym
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
from env import WaterChlorinationEnv
from scenarios import load_scenario

# Data Generation Parameters
NUM_EPISODES_PER_SCENARIO = 1  # Start with 1000, increase if needed
OUTPUT_DIR = "training_data"
OUTPUT_FILENAME = "water_network_trajectories.parquet"


# Define the dimensions of your environment for clarity
# Replace these with your actual environment's dimensions
# obs, _ = gym.make(ENV_ID).reset()
# action_space = gym.make(ENV_ID).action_space
# NUM_STATE_FEATURES = obs.shape[0]
# NUM_ACTIONS = action_space.shape[0]

# --- Helper for OU Noise Policy (optional but recommended) ---
class OUNoise:
    """An Ornstein-Uhlenbeck process for generating temporally correlated noise."""

    def __init__(self, size, mu=0., theta=0.15, sigma=0.2):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.size = size
        self.reset()

    def reset(self):
        self.state = np.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(self.size)
        self.state = x + dx
        return self.state


def generate_trajectories(num_episodes, output_path):
    """Runs simulations and saves all trajectory data to a Parquet file."""
    print(f"Starting data generation for {num_episodes} episodes...")

    all_episode_data = []

    # Initialize the noise process for the action policy
    #action_noise = OUNoise(size=env.action_space.shape[0])
    for scenario_ids in range(10):
        print("Scenario simulation for scenarios with id: ", scenario_ids)
        with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_ids)) as env:
            for episode_idx in tqdm(range(num_episodes), desc="Generating Episodes"):
                try:
                    obs, info = env.reset()
                    #action_noise.reset()
                    done = False

                    episode_records = []
                    step_count = 0
                    while not done:
                        # --- CHOOSE YOUR ACTION POLICY ---
                        # Option 1: Purely random actions
                        action = env.action_space.sample()

                        # Option 2: OU Noise Policy (better for exploration)
                        # This assumes your action space is centered around 0. Adjust if not.
                        #noise = action_noise.sample()
                        # Clip to ensure action is within valid bounds
                        #action = np.clip(noise, env.action_space.low, env.action_space.high)

                        # Take a step in the environment
                        next_obs, reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated

                        # Record the data for this step
                        record = {
                            'episode_id': episode_idx,
                            'step': step_count,
                            'reward': reward,
                            'done': done,
                        }
                        # Add all observation features to the record
                        for i in range(len(obs)):
                            record[f'obs_{i}'] = obs[i]

                        # Add all action features to the record
                        for i in range(len(action)):
                            record[f'action_{i}'] = action[i]

                        episode_records.append(record)

                        obs = next_obs
                        step_count += 1
                except:
                    print("An error occurred")

                all_episode_data.extend(episode_records)

    # Convert the list of dictionaries to a pandas DataFrame
    df = pd.DataFrame(all_episode_data)

    # Save the DataFrame to a Parquet file
    print(f"\nSaving {len(df)} total data points to {output_path}...")
    df.to_parquet(output_path, index=False)
    print("Data generation complete.")

    env.close()


if __name__ == '__main__':
    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define the full path for the output file
    file_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    # Run the generation process
    generate_trajectories(NUM_EPISODES_PER_SCENARIO, file_path)