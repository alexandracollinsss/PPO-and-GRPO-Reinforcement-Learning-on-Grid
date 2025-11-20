from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
import optuna
import os
import numpy as np
from grid_env import GymGridWorld

N_TRIALS = 50  # hyperparameter combinations
TOTAL_TIMESTEPS = 50_000  # Timesteps for each trial
EVAL_FREQ = 5000
N_EVAL_EPISODES = 5

def objective(trial: optuna.Trial) -> float:
    """
    The objective function called by Optuna to train the PPO model
    and return the mean reward for a given set of hyperparameters.
    """

    # 1) Define the Search Space ( values are Optuna's suggested values)
    hyperparams = {
        # Learning rate: Log-uniform standard
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-5, 1e-3),

        # Gamma (Discount factor): Uniform search between 0.9 and 0.999
        'gamma': trial.suggest_uniform('gamma', 0.9, 0.999),

        # n_steps: Categorical search (must be a power of 2 for efficiency)
        'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048]),

        # n_epochs: Categorical search
        'n_epochs': trial.suggest_categorical('n_epochs', [5, 10, 20]),

        # batch_size: Categorical search (must be divisible by n_steps * n_envs)
        'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128])
    }

    # 2) Setup Environment and Logging Directory
    log_dir = os.path.join("./optuna_gridworld_logs", f"trial_{trial.number}")
    os.makedirs(log_dir, exist_ok=True)

    vec_env = make_vec_env(GymGridWorld, n_envs=1, env_kwargs={'n': 5})

    # 3. Model Initialization
    model = PPO("MlpPolicy",
                vec_env,
                verbose=0,
                tensorboard_log=log_dir,
                **hyperparams
                )

    # 4) Define Evaluation Callback
    # separate environment for stable evaluation
    eval_env = GymGridWorld(n=5)

    # saves the best model and provides the mean reward metric
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True
    )

    # 5) Train the Model
    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)
    except Exception as e:
        # Penalize trials that crash during training
        return -100.0

    # 6_ Retrieve the Objective Score
    # The EvalCallback saves the results to a numpy file in the log_dir
    try:
        # Load the saved best mean reward
        results_path = os.path.join(log_dir, "evaluations.npz")
        if not os.path.exists(results_path):
            return -100.0  # Failed to save results

        data = np.load(results_path)
        return data['results'][:, 0].max()

    except Exception:
        return -100.0


if __name__ == '__main__':
    # 1) Create the Study
    # maximize the parameters that give the highest mean reward.
    study = optuna.create_study(direction="maximize")

    print("Starting Bayesian Optimization with Optuna...")

    # 2) Optimization
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    # 3) Output Final Results
    print("\n--- Optimization Complete ---")
    print(f"Best Mean Reward Found: {study.best_value}")
    print("Best Hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")