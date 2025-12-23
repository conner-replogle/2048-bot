import gymnasium as gym
from game2048_env import Game2048Env
from stable_baselines3 import PPO
import time
import os

def watch_agent(model_path="ppo_2048_final"):
    # Check if model exists (SB3 adds .zip extension)
    if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
        print(f"Model file '{model_path}' not found.")
        print("Please run 'python train_agent.py' first to train a model.")
        return

    # Create the environment
    env = Game2048Env()
    
    # Load the trained model
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)

    obs, info = env.reset()
    print("Initial State:")
    env.render()
    
    terminated = False
    truncated = False
    step = 0
    
    while not (terminated or truncated):
        # Predict action
        # deterministic=True means it picks the action with highest probability
        action, _states = model.predict(obs, deterministic=True)
        
        # Take action
        obs, reward, terminated, truncated, info = env.step(action)
        
        print(f"Step: {step+1}, Action: {action}, Reward: {reward}, Score: {info['score']}")
        env.render()
        step += 1
        
        # Add a small delay to make it watchable
        time.sleep(0.1)

    print("Game Over")
    print(f"Final Score: {info['score']}")

if __name__ == "__main__":
    # You can change this to point to a specific checkpoint in models/ directory
    # e.g. watch_agent("models/ppo_2048_10000_steps")
    watch_agent("ppo_2048_final")
