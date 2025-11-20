import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridWorld:
    """logic for a simple 5x5 Grid World."""
    def __init__(self, n=5):
        self.n = n
        self.size = self.n * self.n
        self.start_state = (0, 0)
        self.goal_state = (self.n - 1, self.n - 1)
        self.current_state = self.start_state
        self.action_space_size = 4

    def get_state_space_size(self):
        return self.size

    def reset(self):
        self.current_state = self.start_state
        return self.state_to_index(self.current_state)

    def state_to_index(self, state):
        r, c = state
        return r * self.n + c

    def step(self, action):
        r, c = self.current_state

        # 0:Up, 1:Down, 2:Left, 3:Right
        action_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = action_map[action]
        r_new, c_new = r + dr, c + dc

        # Check bounds and update state
        if 0 <= r_new < self.n and 0 <= c_new < self.n:
            self.current_state = (r_new, c_new)

        terminated = self.current_state == self.goal_state
        # Goal reward is +10.0, every other step is a cost of -1.0
        reward = 10.0 if terminated else -1.0

        return self.state_to_index(self.current_state), reward, terminated


class GymGridWorld(gym.Env):
    """Gymnasium wrapper for GridWorld."""
    # including to comply with Gymnasium API standard
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, n=5, render_mode=None):
        super().__init__()
        self.grid_world = GridWorld(n=n)
        self.action_space = spaces.Discrete(self.grid_world.action_space_size)
        self.observation_space = spaces.Discrete(self.grid_world.get_state_space_size())
        self.render_mode = render_mode

    def step(self, action):
        next_state, reward, terminated = self.grid_world.step(action)

        # Gymnasium standard requires a 'truncated' flag and an 'info' dict
        truncated = False
        info = {}

        # Render if mode is set
        if self.render_mode == "human":
            self._render_frame()

        return next_state, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        initial_state = self.grid_world.reset()
        info = {}

        if self.render_mode == "human":
            self._render_frame()

        return initial_state, info

    def _render_frame(self):
        if self.render_mode == "human":
            r, c = self.grid_world.current_state
            print(f"Current State: ({r}, {c})")

    def render(self):
        # A simple visualization return for completeness
        if self.render_mode == "rgb_array":
            return np.zeros((self.grid_world.n, self.grid_world.n, 3), dtype=np.uint8)
        else:
            return self._render_frame()