import torch
import numpy as np
from sb3_contrib.trpo.trpo import TRPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.type_aliases import RolloutBufferSamples
from stable_baselines3.common.utils import get_device
from gymnasium import spaces
from typing import Union, List

# List of parameters excluded by Stable-Baselines3 BaseAlgorithm
BASE_ALGO_EXCLUSIONS = [
    "policy", "env", "_logger", "eval_env", "optimizer",
    "policy_kwargs", "observation_space", "action_space",
    "device", "lr_schedule",
]

# 1) Custom Buffer for Monte Carlo Returns
class GRPO_RolloutBuffer(RolloutBuffer):
    def __init__(
            self,
            buffer_size: int,
            observation_space: spaces.Space,
            action_space: spaces.Space,
            device: Union[torch.device, str] = "auto",
            gae_lambda: float = 1.0,
            gamma: float = 0.99,
            n_envs: int = 1,
    ):
        super().__init__(
            buffer_size, observation_space, action_space, device, gae_lambda, gamma, n_envs,
        )

        # ensure that the essential arrays—self.rewards, self.dones, and self.values—exist and have the correct shape which is a common issue
        if not hasattr(self, 'rewards') or self.rewards.shape != (buffer_size, n_envs):
            self.rewards = np.zeros((buffer_size, n_envs), dtype=np.float32)
        if not hasattr(self, 'dones') or self.dones.shape != (buffer_size, n_envs):
            self.dones = np.zeros((buffer_size, n_envs), dtype=np.float32)
        if not hasattr(self, 'values') or self.values.shape != (buffer_size, n_envs):
            self.values = np.zeros((buffer_size, n_envs), dtype=np.float32)

    def compute_returns_and_advantage(self, last_values: torch.Tensor, dones: torch.Tensor) -> None:
        """Compute Monte Carlo returns and GRPO advantages (R - R_bar)."""
        rewards_tensor = torch.as_tensor(self.rewards, dtype=torch.float32, device=self.device)
        dones_tensor = torch.as_tensor(self.dones, dtype=torch.float32, device=self.device)

        self.returns = torch.zeros((self.buffer_size, self.n_envs), dtype=torch.float32, device=self.device)
        self.advantages = torch.zeros((self.buffer_size, self.n_envs), dtype=torch.float32, device=self.device)

        # 1) Compute Monte Carlo Returns (R_t)
        last_return = 0
        for step in reversed(range(self.buffer_size)):
            last_return = rewards_tensor[step] + self.gamma * last_return * (1.0 - dones_tensor[step])
            self.returns[step] = last_return

        # 2) Compute GRPO Advantage (R_t - R_bar)
        all_returns = self.returns.flatten()
        mean_return = all_returns.mean()
        self.advantages = self.returns - mean_return


# 2. Custom GRPO Class (Modified TRPO)
class GRPO(TRPO):

    #a standard method (function) to satisfy the base class's explicit call: self._excluded_save_params()
    def _excluded_save_params(self) -> List[str]:
        """Returns the list of attributes that must not be saved."""
        custom_excludes = [
            "rollout_buffer",
            "_policy_objective",
            # Additional exclusions for TRPO internal state that might be unpicklable
            "policy_optimizer",
            "_policy_target",
            "_old_policy_params",
            "kl_constraint",
        ]

        # Use set union to combine the base list and custom exclusions
        return list(set(BASE_ALGO_EXCLUSIONS) | set(custom_excludes))

    def __init__(self, *args, **kwargs):
        kwargs["rollout_buffer_class"] = GRPO_RolloutBuffer
        kwargs["n_critic_updates"] = 0

        if kwargs.get("n_steps", 0) < 2048:
            print("WARNING: GRPO/TRPO with Monte Carlo returns works better with n_steps >= 2048.")

        super().__init__(*args, **kwargs)

    def train(self) -> None:
        """
        Overrides TRPO.train() to inject the GRPO policy objective and
        fix data type/logging conflicts.
        """
        self.rollout_buffer.get(self.batch_size)

        def grpo_policy_objective(samples: RolloutBufferSamples) -> torch.Tensor:
            log_prob, _, entropy = self.policy.evaluate_actions(samples.observations, samples.actions)
            grpo_advantages = samples.advantages

            policy_loss = -(log_prob * grpo_advantages).mean()
            policy_loss = policy_loss - self.ent_coef * entropy.mean()
            return policy_loss

        # Set the custom objective function
        if not hasattr(self, '_policy_objective'):
            self._policy_objective = lambda samples: torch.tensor(0.0, device=self.device)

        original_policy_objective = self._policy_objective
        self._policy_objective = grpo_policy_objective

        # convert PyTorch Tensors back to NumPy Arrays for TRPO's utility functions.
        original_returns = self.rollout_buffer.returns

        if isinstance(original_returns, torch.Tensor):
            np_returns = original_returns.cpu().numpy()
        else:
            np_returns = original_returns

        self.rollout_buffer.returns = np_returns

        # when NAN: Set values = returns to force value_loss = 0.0 for logging.
        self.rollout_buffer.values = np_returns.copy()

        try:
            # try the original TRPO training logic
            super().train()
        finally:
            # Restore the original PyTorch Tensors and objective function
            self.rollout_buffer.returns = original_returns
            self.rollout_buffer.values = original_returns  # Restore to the original tensor
            self._policy_objective = original_policy_objective