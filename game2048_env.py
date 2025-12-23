import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

class Game2048Env(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self):
        super(Game2048Env, self).__init__()
        # 4x4 grid
        self.width = 4
        self.height = 4
        self.size = self.width * self.height

        # Actions: 0: Left, 1: Up, 2: Right, 3: Down
        self.action_space = spaces.Discrete(4)

        # Observation space: 4x4 grid with values being powers of 2.
        # We can use a Box space. The max value is theoretically 2^16 (65536) or higher, 
        # but practically 2048, 4096 etc. Let's use a high enough upper bound.
        # Using float32 for compatibility, though values are integers.
        self.observation_space = spaces.Box(low=0, high=2**30, shape=(4, 4), dtype=np.int64)

        self.board = np.zeros((4, 4), dtype=np.int64)
        self.score = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = np.zeros((4, 4), dtype=np.int64)
        self.score = 0
        self.spawn_tile()
        self.spawn_tile()
        return self.board.copy(), {}

    def step(self, action):
        # 0: Left, 1: Up, 2: Right, 3: Down
        # To simplify logic, we can rotate the board so that we always process a "Left" move,
        # then rotate back.
        # Left: 0 rotations
        # Up: 1 rotation counter-clockwise (or transpose + flip?)
        # Right: 2 rotations
        # Down: 3 rotations
        
        # Actually, let's define rotations to align with "Left" logic
        # If we want to move UP, we rotate 90 deg counter-clockwise, move LEFT, then rotate back.
        
        rotated_board = np.rot90(self.board, k=action)
        new_board, reward = self._move_left(rotated_board)
        self.board = np.rot90(new_board, k=-action)
        
        self.score += reward
        
        # If board changed, spawn a new tile
        if not np.array_equal(rotated_board, new_board):
            self.spawn_tile()
        else:
            reward = -10
            
        # Check if game over
        terminated = False
        if self.is_game_over():
            terminated = True
            
        truncated = False
            
        return self.board.copy(), float(reward), terminated, truncated, {'score': self.score}

    def _move_left(self, board):
        # Moves all tiles to the left and merges them
        new_board = np.zeros((4, 4), dtype=np.int64)
        total_reward = 0
        
        for r in range(4):
            # Extract row
            row = board[r]
            # Remove zeros
            non_zero = row[row != 0]
            
            new_row = []
            skip = False
            for i in range(len(non_zero)):
                if skip:
                    skip = False
                    continue
                
                if i + 1 < len(non_zero) and non_zero[i] == non_zero[i+1]:
                    merged_val = non_zero[i] * 2
                    new_row.append(merged_val)
                    total_reward += merged_val
                    skip = True
                else:
                    new_row.append(non_zero[i])
            
            # Pad with zeros
            new_row = new_row + [0] * (4 - len(new_row))
            new_board[r] = np.array(new_row)
            
        return new_board, total_reward

    def spawn_tile(self):
        empty_cells = list(zip(*np.where(self.board == 0)))
        if empty_cells:
            r, c = empty_cells[self.np_random.choice(len(empty_cells))]
            # 90% chance of 2, 10% chance of 4
            self.board[r, c] = 2 if self.np_random.random() < 0.9 else 4

    def is_game_over(self):
        # Game is over if no empty cells and no adjacent merges possible
        if np.any(self.board == 0):
            return False
        
        # Check horizontal merges
        for r in range(4):
            for c in range(3):
                if self.board[r, c] == self.board[r, c+1]:
                    return False
                    
        # Check vertical merges
        for c in range(4):
            for r in range(3):
                if self.board[r, c] == self.board[r+1, c]:
                    return False
                    
        return True

    def render(self):
        s = 'Score: {}\n'.format(self.score)
        for r in range(4):
            for c in range(4):
                s += '{:6d}'.format(self.board[r, c])
            s += '\n'
        print(s)
