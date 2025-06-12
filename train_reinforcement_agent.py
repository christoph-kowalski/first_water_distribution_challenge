import gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from sb3_contrib import RecurrentPPO
from env import WaterChlorinationEnv
from epyt_flow.simulation import ScenarioConfig
from epyt_control.envs.actions import SpeciesInjectionAction
from stable_baselines3 import A2C

from scenarios import load_scenario

print("A2C with RecurrentActorCriticPolicy and 10_000_000 timesteps")
# --- Initialize environment ---
env = WaterChlorinationEnv(**load_scenario(scenario_id=0))

# --- Train PPO agent ---
model = RecurrentPPO("MlpLstmPolicy", env, verbose=1, device="cuda")
model.learn(total_timesteps=10_000_000)

# --- Save model ---
model.save("a2c_10000000_recurrent_policy")
