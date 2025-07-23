# Your main training script (e.g., train_agent.py)

# Use gymnasium instead of gym for modern compatibility
import gymnasium as gym 
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from sb3_contrib import RecurrentPPO
# Assuming your environment definition is in env.py
from env import WaterChlorinationEnv 
from epyt_flow.simulation import ScenarioConfig
from epyt_control.envs.actions import SpeciesInjectionAction
# Import the new wrapper
from enriched_env_wrapper_version2 import EnrichedStateWrapper 

from scenarios import load_scenario

# ==================================================================
# IMPORTANT NOTE: PPO vs RecurrentPPO
# You are using RecurrentPPO, which adds an LSTM layer to the agent itself.
# You are ALSO using an LSTM world model via the wrapper.
# This might be redundant (two LSTMs trying to learn the dynamics).
#
# Recommendation: Now that your state is enriched by the world model, 
# the environment might be Markovian enough for standard PPO. 
# Try switching back to standard PPO first, as it often trains faster 
# and more stably if the state representation is good.
# ==================================================================
USE_RECURRENT = False # Set to True to use your original RecurrentPPO

if USE_RECURRENT:
    print("Training RecurrentPPO with Enriched State")
    Algorithm = RecurrentPPO
    Policy = "MlpLstmPolicy"
else:
    print("Training PPO (MlpPolicy) with Enriched State")
    Algorithm = PPO
    Policy = "MlpPolicy"


# --- Initialize base environment ---
base_env = WaterChlorinationEnv(**load_scenario(scenario_id=0))

# --- Wrap the environment with the LSTM World Model ---
env = EnrichedStateWrapper(base_env)

# Optional: Check the environment compatibility
# check_env(env) 

# --- Train PPO agent ---
# Initialize the chosen algorithm (PPO or RecurrentPPO)
model = Algorithm(Policy, env, verbose=1, device="cuda", learning_rate=1e-4, n_steps=4096, batch_size=128, n_epochs=20, gamma=0.995, gae_lambda=0.95,ent_coef=0.01,policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))

# --- Train ---
model.learn(total_timesteps=2_000_000)

# --- Save model ---
model_name = "ppo_enriched_bidirectional2207_2M_new_reward" if not USE_RECURRENT else "recurrent_ppo_enriched_bidirectional_1M"
model.save(model_name + "mixed_stats")

print(f"Training finished. Model saved as {model_name}")
