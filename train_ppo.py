from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from grid_env import GymGridWorld

if __name__ == '__main__':
    # 1) Environment Setup
    # make_vec_env does required vectorization for SB3
    vec_env = make_vec_env(GymGridWorld, n_envs=1, env_kwargs={'n': 5}) # how much does PPO benifet from a greater number of parallel environments?

    # 2) Model Initialization (MlpPolicy = Multi-layer Perceptron)
    model = PPO("MlpPolicy", # Multi-layer Perceptron which is a standard feedforward neural network that will will learn to map the state observations (the grid location index) to the best action
                vec_env,
                verbose=1,
                learning_rate=3.1203796646195164e-05,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.9278081734418212,
                tensorboard_log="./ppo_gridworld_tensorboard/")

    print("Starting PPO training...")

    # 3) Train the model for 200,000 timesteps
    model.learn(total_timesteps=200_000, log_interval=4)

    # 4) Save the trained model
    model_path = "ppo_gridworld_model.zip"
    model.save(model_path)
    print(f"\nTraining complete. Model saved to {model_path}")
