import gymnasium as gym
from game2048_env import Game2048Env
import numpy as np

def test_env():
    env = Game2048Env()
    obs, info = env.reset()
    print("Initial State:")
    env.render()
    
    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 100:
        action = env.action_space.sample() # Random action
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step: {steps+1}, Action: {action}, Reward: {reward}, Done: {terminated or truncated}")
        env.render()
        steps += 1
        
    print("Game Over")
    print("Final Score:", info['score'])

if __name__ == "__main__":
    test_env()
