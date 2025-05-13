import gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from env import WaterChlorinationEnv
from epyt_flow.simulation import ScenarioConfig
from epyt_control.envs.actions import SpeciesInjectionAction
from stable_baselines3 import A2C

from scenarios import load_scenario


# --- Initialize environment ---
env = WaterChlorinationEnv(**load_scenario(scenario_id=0))

# --- Train PPO agent ---
model = A2C("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1)

# --- Save model ---
model.save("a2c_chlorination")
