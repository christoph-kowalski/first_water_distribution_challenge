import os
import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

import gymnasium as gym 
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from sb3_contrib import RecurrentPPO
# Assuming your environment definition is in env.py
from env import WaterChlorinationEnv 



from enriched_env_wrapper_pytorch import EnrichedStateWrapper 
from scenarios import load_scenario

SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_big_net_new_pytorch.gz'
WORLD_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_big_net_new_pytorch.pth'


# ==================================================================
#  1. Configuration Dictionary (W&B Best Practice)
# ==================================================================
# Centralize all hyperparameters in a config dictionary.
# This gets automatically logged to W&B for easy tracking.
config = {
    "policy_type": "MlpPolicy",
    "total_timesteps": 2_000_000,
    "env_id": "WaterChlorination-v0",
    "scenario_id": 0,
    "learning_rate": 2e-4,
    "n_steps": 4096,
    "batch_size": 128,
    "n_epochs": 20,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
    "policy_kwargs": dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
}

# ==================================================================
#  2. Initialize W&B Run
# ==================================================================
# This creates a new "run" in your W&B project.
run = wandb.init(
    project="water-chlorine-control", # Name of your project
    config=config,                    # The hyperparameter dictionary
    sync_tensorboard=True,            # Automatically syncs SB3's TensorBoard logs
    monitor_gym=True,                 # Automatically log video of the agent
    save_code=True,                   # Saves the main script to W&B
)

# --- Initialize base environment ---
# Note: For callbacks, it's best to create separate train and eval environments
print("Creating Training Environment...")
base_train_env = WaterChlorinationEnv(**load_scenario(scenario_id=config["scenario_id"]))
train_env = EnrichedStateWrapper(base_train_env,model_path=WORLD_MODEL_PATH, scaler_path=SCALER_PATH)

print("Creating Evaluation Environment...")
base_eval_env = WaterChlorinationEnv(**load_scenario(scenario_id=config["scenario_id"]))
eval_env = EnrichedStateWrapper(base_eval_env,model_path=WORLD_MODEL_PATH, scaler_path=SCALER_PATH)


# ==================================================================
#  3. Set up Callbacks
# ==================================================================

# --- WandbCallback for logging ---
# This callback will log all metrics, like rewards, losses, etc. to W&B.
# It can also save model checkpoints periodically to W&B.
wandb_callback = WandbCallback(
    model_save_path=f"models/{run.id}", # Save models in a directory named after the run ID
    model_save_freq=50000,             # Save a model every 50,000 steps
    gradient_save_freq=100000,         # Log gradients every 100,000 steps
    verbose=2,
)

# --- EvalCallback for finding the BEST model ---
# This is the most important callback for robust training.
# It periodically evaluates the agent and saves only the model with the highest reward.
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=f"./models/{run.id}/best_model/", # Path to save the best model
    log_path=f"./models/{run.id}/results/",               # Path to save evaluation results
    eval_freq=10000,                                      # Evaluate every 10,000 steps
    n_eval_episodes=5,                                    # Run 5 full episodes for each evaluation
    deterministic=True,                                   # Use deterministic actions for a true performance measure
    render=False,
)

# --- Initialize PPO agent ---
# We now pass the parameters from the config dictionary
model = PPO(
    policy=config["policy_type"],
    env=train_env,
    learning_rate=config["learning_rate"],
    n_steps=config["n_steps"],
    batch_size=config["batch_size"],
    n_epochs=config["n_epochs"],
    gamma=config["gamma"],
    gae_lambda=config["gae_lambda"],
    ent_coef=config["ent_coef"],
    policy_kwargs=config["policy_kwargs"],
    verbose=1,
    device="cuda",
    tensorboard_log=f"runs/{run.id}" # Log tensorboard data in a run-specific directory
)

# ==================================================================
#  4. Train the Model with Both Callbacks
# ==================================================================
# Pass a list of callbacks to the learn method.
# The EvalCallback will find the best model, and the WandbCallback will log everything.
print("--- Starting Training ---")
model.learn(
    total_timesteps=config["total_timesteps"],
    callback=[wandb_callback, eval_callback] # Use both callbacks!
)

# --- Finish the W&B Run ---
run.finish()

# No need to save the final model manually, EvalCallback has already saved the best one.
print("--- Training Finished ---")
print(f"The best performing model is saved in ./models/{run.id}/best_model/")
