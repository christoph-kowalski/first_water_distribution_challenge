import gymnasium as gym
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import argparse

# --- Assume these are in your project ---
from env import WaterChlorinationEnv
from scenarios import load_scenario

# --- Configuration ---
NUM_EPISODES_PER_SCENARIO = 100
OUTPUT_DIR = "train_data_100/parallel"

# --- Helper for OU Noise Policy (still useful to have) ---
class OUNoise:
    # ... (OUNoise class code remains the same as before) ...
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

def generate_trajectories(scenario_id, num_episodes, output_file):
    """
    Runs simulations for a SINGLE scenario and saves trajectory data.
    If an episode fails, it is discarded and a new one is attempted until
    the target number of successful episodes is generated.
    """
    print(f"Starting data generation for Scenario {scenario_id}...")
    
    successful_episodes_data = []
    
    # Use a progress bar that tracks successful episodes
    pbar = tqdm(total=num_episodes, desc=f"Scenario {scenario_id}")

    # Load the environment once for the entire scenario generation
    try:
        with WaterChlorinationEnv(**load_scenario(scenario_id=scenario_id)) as env:
            # This outer loop ensures we get the required number of SUCCE$$FUL episodes
            while len(successful_episodes_data) < num_episodes:
                # This inner try/except handles errors within a single episode run
                try:
                    obs, info = env.reset()
                    done = False
                    step_count = 0
                    single_episode_records = [] # Store records for this attempt

                    while not done:
                        # --- CHOOSE YOUR ACTION POLICY ---
                        
                        # --- Policy 1: Random Exploration (STRONGLY RECOMMENDED FOR DATA GENERATION) ---
                        # This policy explores the action space to create a rich dataset
                        # for training the predictive model.
                        action = env.action_space.sample()
                        
                        # --- Policy 2: "Default to Zero" (NOT recommended for data generation) ---
                        # This policy is not very useful for creating a dataset because the
                        # predictor won't learn the effects of different actions.
                        # It's more of a baseline control policy.
                        # action = np.zeros(env.action_space.shape)

                        next_obs, reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        
                        # Create a globally unique episode ID
                        global_episode_id = f"{scenario_id}_{len(successful_episodes_data)}"

                        record = {
                            'episode_id': global_episode_id,
                            'step': step_count,
                            'reward': reward,
                            'done': done,
                        }
                        
                        obs_dict = {f'obs_{i}': val for i, val in enumerate(obs)}
                        action_dict = {f'action_{i}': val for i, val in enumerate(action)}
                        record.update(obs_dict)
                        record.update(action_dict)
                        
                        single_episode_records.append(record)
                        obs = next_obs
                        step_count += 1

                    # If we reach here, the episode completed without error
                    successful_episodes_data.append(single_episode_records)
                    pbar.update(1) # Update the progress bar for one successful episode

                except Exception as e:
                    # An error occurred in this episode attempt. Print it and try again.
                    tqdm.write(f"  [Scenario {scenario_id}] Episode failed: {e}. Discarding and retrying...")
                    # The while loop will just continue to the next iteration
                    continue 
    
    except Exception as e:
        print(f"FATAL: Could not initialize environment for scenario {scenario_id}: {e}")
        pbar.close()
        return

    pbar.close()

    # Flatten the list of lists into a single list of records
    all_records = [record for episode in successful_episodes_data for record in episode]

    if not all_records:
        print(f"No data successfully generated for scenario {scenario_id}. Skipping file save.")
        return

    df = pd.DataFrame(all_records)
    print(f"\nConverting {len(all_records)} data points to NumPy arrays for saving...")

    # 1. Convert the list of dictionaries to a DataFrame (this is still the easiest way)
    df = pd.DataFrame(all_records)

    # 2. Prepare a dictionary to hold all the data as NumPy arrays
    data_to_save = {}
    
    # Extract each column from the DataFrame and add it to the dictionary
    for col in df.columns:
        data_to_save[col] = df[col].to_numpy()

    # 3. Save the dictionary of arrays to a compressed .npz file
    #    np.savez_compressed is preferred over np.savez for smaller file sizes.
    print(f"Saving data for scenario {scenario_id} to {output_file}...")
    np.savez_compressed(output_file, **data_to_save)
    
    print(f"Finished scenario {scenario_id}.")

    print(f"Finished scenario {scenario_id}.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate water network training data for a specific scenario.")
    parser.add_argument('--scenario_id', type=int, required=True, help='The ID of the scenario to simulate.')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    file_path = os.path.join(OUTPUT_DIR, f"trajectory_data_scenario_{args.scenario_id}.parquet")
    
    generate_trajectories(args.scenario_id, NUM_EPISODES_PER_SCENARIO, file_path)
