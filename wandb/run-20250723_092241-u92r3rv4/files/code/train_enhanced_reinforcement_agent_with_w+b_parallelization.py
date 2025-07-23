import os
import sys
import wandb
os.environ["WANDB_DISABLE_TF_PATCH"] = "true"
os.environ["WANDB_DISABLE_KERAS_PATCH"] = "true"
from wandb.integration.sb3 import WandbCallback
import multiprocessing as mp
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env # <-- Import this
import gymnasium as gym 
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
#from sb3_contrib import RecurrentPPO
# Assuming your environment definition is in env.py
from env import WaterChlorinationEnv 
from enriched_env_wrapper_pytorch import EnrichedStateWrapper  
from scenarios import load_scenario
SCALER_PATH = 'train_data_100/data_scaler_episodic_l12_h15steps_bidirectional_net_new_pytorch.gz'
WORLD_MODEL_PATH = 'train_data_100/chlorine_predictor_episodic_best_l12_h15steps_bidirectional_net_new_pytorch.pth'

def make_env(env_class, rank, seed=0, env_kwargs=None, wrapper_class=None, wrapper_kwargs=None):
    """
    Utility function for multiprocessed envs.
    :param env_class: (class) the environment class
    :param rank: (int) index of the subprocess
    :param seed: (int) the initial seed for RNG
    :param env_kwargs: (dict) keyword arguments for the environment constructor
    :param wrapper_class: (class) the wrapper to apply
    :param wrapper_kwargs: (dict) keyword arguments for the wrapper constructor
    """
    if env_kwargs is None:
        env_kwargs = {}
    if wrapper_kwargs is None:
        wrapper_kwargs = {}
        
    def _init():
        env = env_class(**env_kwargs)
        if wrapper_class is not None:
            env = wrapper_class(env, **wrapper_kwargs)
        env.reset(seed=seed + rank) # Seed each environment differently
        return env
    return _init

class TensorFlowPoisonPill:
    def __init__(self, name="tensorflow"):
        self._name = name
        
    def __getattr__(self, name):
        # This method is called whenever code tries to access an attribute,
        # e.g., tensorflow.keras or tensorflow.config
        raise ImportError(
            f"FATAL: A rogue attempt was made to access '{self._name}.{name}'. "
            "TensorFlow should NOT be imported in this PyTorch-based RL training script. "
            "Find and remove the offending import statement."
        )

# We overwrite the entries for tensorflow and its common submodules
# in Python's list of loaded modules.
sys.modules['tensorflow'] = TensorFlowPoisonPill('tensorflow')
sys.modules['keras'] = TensorFlowPoisonPill('keras')
sys.modules['tensorflow.keras'] = TensorFlowPoisonPill('tensorflow.keras')



# This guard is CRITICAL for parallelization
if __name__ == "__main__":
    # Force 'spawn' start method for clean subprocesses
    try:
        mp.set_start_method('spawn', force=True)
        print("Set multiprocessing start method to 'spawn'.")
    except RuntimeError:
        pass

    # ==================================================================
    #  1. Configuration Dictionary
    # ==================================================================
    config = {
        "policy_type": "MlpPolicy",
        "total_timesteps": 2_000_000,
        "env_id": "WaterChlorination-v0",
        "scenario_id": 0,
        "num_cpu": 12,  # <-- Number of parallel environments to run
        "learning_rate": 1e-4,
        "n_steps": 4096,
        "batch_size": 128,
        "n_epochs": 20,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "ent_coef": 0.01,
        "policy_kwargs": dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
    }
    
    # Initialize W&B Run
    run = wandb.init(
        project="water-chlorine-control-speed-test",
        config=config,
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
    )

    # ==================================================================
    #  2. Create the Parallelized Environment
    # ==================================================================
    # This function will create `num_cpu` copies of your environment,
    # each wrapped and running in its own process.

    env_kwargs = dict(**load_scenario(scenario_id=config["scenario_id"]))
    wrapper_kwargs=dict(model_path=WORLD_MODEL_PATH, scaler_path=SCALER_PATH)

    # Create a list of environment-making functions
    env_fns = [
        make_env(
            env_class=WaterChlorinationEnv,
            rank=i,
            env_kwargs=env_kwargs,
            wrapper_class=EnrichedStateWrapper,
            wrapper_kwargs=wrapper_kwargs
        )
        for i in range(config["num_cpu"])
    ]

    # Instantiate SubprocVecEnv directly, passing the start_method
    train_env = SubprocVecEnv(env_fns, start_method='spawn')
    
    # The evaluation environment can remain a single instance
    eval_env = EnrichedStateWrapper(WaterChlorinationEnv(**load_scenario(scenario_id=config["scenario_id"])), model_path=WORLD_MODEL_PATH, scaler_path=SCALER_PATH)

        # ==================================================================
    #  3. Set up Callbacks
    # ==================================================================

    # --- WandbCallback for logging ---
    wandb_callback = WandbCallback(
        model_save_path=f"models/{run.id}",
        model_save_freq=50000,
        gradient_save_freq=100000,
        verbose=2,
    )

    # --- EvalCallback for finding the BEST model ---
    # This is the line that caused the error.
    # We replace '...' with the actual arguments.
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"./models/{run.id}/best_model/",
        log_path=f"./models/{run.id}/results/",
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # --- Initialize PPO agent ---
    # The agent automatically detects that it's a vectorized (parallel) environment.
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


    # --- Train the Model ---
    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=[wandb_callback, eval_callback]
    )

    run.finish()
