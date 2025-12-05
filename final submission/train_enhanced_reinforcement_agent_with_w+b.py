import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.callbacks import EvalCallback
import gymnasium as gym 
from stable_baselines3 import PPO
#from sb3_contrib import RecurrentPPO
from env import WaterChlorinationEnv
from enriched_env_wrapper import EnrichedStateWrapper
from scenarios import load_scenario

SCALER_PATH = 'data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz'
WORLD_MODEL_PATH = 'chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5'

config = {
    "policy_type": "MlpPolicy",
    "total_timesteps": 2_000_000,
    "env_id": "WaterChlorination",
    "scenario_id": 1,
    "learning_rate": 2e-4,
    "n_steps": 4096,
    "batch_size": 128,
    "n_epochs": 20,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
    "policy_kwargs": dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
}

run = wandb.init(
    project="water-chlorine-control",
    config=config,
    sync_tensorboard=True,
    monitor_gym=True,
    save_code=True,
)
base_train_env = WaterChlorinationEnv(**load_scenario(scenario_id=config["scenario_id"]))
train_env = EnrichedStateWrapper(base_train_env, model_path = WORLD_MODEL_PATH, scaler_path=SCALER_PATH)
print("Created Enriched Env")

wandb_callback = WandbCallback(
    model_save_path=f"models/{run.id}",
    model_save_freq=50000,
    gradient_save_freq=100000,
    verbose=2,
)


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

print("--- Starting Training ---")
model.learn(
    total_timesteps=config["total_timesteps"],
    callback=[wandb_callback]
)
run.finish()