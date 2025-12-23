import gymnasium as gym
from game2048_env import Game2048Env
import os

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback
except ImportError:
    print("Please install stable-baselines3 to run this script.")
    print("pip install stable-baselines3 shimmy gymnasium")
    exit(1)

def train():
    # Create log dir
    log_dir = "logs/"
    os.makedirs(log_dir, exist_ok=True)

    # Create and wrap the environment
    env = Game2048Env()
    env = Monitor(env, log_dir)
    env = DummyVecEnv([lambda: env])

    # Initialize the agent
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        tensorboard_log=log_dir,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
    )

    # Create checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=10000, 
        save_path='./models/',
        name_prefix='ppo_2048'
    )

    # Train the agent
    print("Starting training...")
    model.learn(total_timesteps=100000, callback=checkpoint_callback)
    
    # Save the final model
    model.save("ppo_2048_final")
    print("Training finished. Model saved.")

if __name__ == "__main__":
    train()
