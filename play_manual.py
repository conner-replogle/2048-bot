import gymnasium as gym
from game2048_env import Game2048Env
import sys

def get_action():
    action_map = {
        'w': 1, # Up
        'a': 0, # Left
        's': 3, # Down
        'd': 2, # Right
    }
    
    while True:
        try:
            user_input = input("Enter move (w/a/s/d) or q to quit: ").lower().strip()
            if user_input == 'q':
                return None
            if user_input in action_map:
                return action_map[user_input]
            print("Invalid input. Please use w, a, s, or d.")
        except EOFError:
            return None

def play_manual():
    env = Game2048Env()
    obs, info = env.reset()
    
    print("2048 Manual Play")
    print("Controls: w=Up, a=Left, s=Down, d=Right, q=Quit")
    
    terminated = False
    truncated = False
    while not (terminated or truncated):
        env.render()
        action = get_action()
        
        if action is None:
            print("Quitting game.")
            break
            
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Reward: {reward}, Score: {info['score']}")
        
    if terminated or truncated:
        env.render()
        print("Game Over!")
        print(f"Final Score: {env.score}")

if __name__ == "__main__":
    play_manual()
