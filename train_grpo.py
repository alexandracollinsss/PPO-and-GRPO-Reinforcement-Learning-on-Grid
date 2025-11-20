from stable_baselines3.common.env_util import make_vec_env
from grid_env import GymGridWorld
from custom_grpo import GRPO

if __name__ == '__main__':
    # 1) Environment Setup
    vec_env = make_vec_env(GymGridWorld, n_envs=1, env_kwargs={'n': 5})

    # 2) Model Initialization
    model = GRPO("MlpPolicy",
                 vec_env,
                 verbose=1,
                 learning_rate=0.0001,
                 n_steps=2048,
                 batch_size=64,
                 gamma=0.99,
                 cg_max_steps=15,
                 n_critic_updates=0,
                 tensorboard_log="./grpo_gridworld_tensorboard/")

    print("Starting Custom GRPO training with Monte Carlo Returns...")

    # 3) Train the model
    model.learn(total_timesteps=200_000, log_interval=4)

    # 4) Save the trained model
    model_path = "grpo_gridworld_model.zip"
    model.save(model_path, exclude=["env"])

    print(f"\nTraining complete. Custom GRPO Model saved to {model_path}")