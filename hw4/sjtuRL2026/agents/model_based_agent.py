from typing import Callable, Optional, Tuple
import numpy as np
import torch.nn as nn
import torch
import gym
from sjtuRL2026.infrastructure import pytorch_util as ptu


class ModelBasedAgent(nn.Module):
    def __init__(
        self,
        env: gym.Env,
        make_dynamics_model: Callable[[Tuple[int, ...], int], nn.Module],
        make_optimizer: Callable[[nn.ParameterList], torch.optim.Optimizer],
        ensemble_size: int,
        mpc_horizon: int,
        mpc_strategy: str,
        mpc_num_action_sequences: int,
        cem_num_iters: Optional[int] = None,
        cem_num_elites: Optional[int] = None,
        cem_alpha: Optional[float] = None,
    ):
        super().__init__()
        self.env = env
        self.mpc_horizon = mpc_horizon
        self.mpc_strategy = mpc_strategy
        self.mpc_num_action_sequences = mpc_num_action_sequences
        self.cem_num_iters = cem_num_iters
        self.cem_num_elites = cem_num_elites
        self.cem_alpha = cem_alpha

        assert mpc_strategy in (
            "random",
            "cem",
        ), f"'{mpc_strategy}' is not a valid MPC strategy"
        if mpc_strategy == "cem":
            if cem_num_iters is None or cem_num_iters < 1:
                raise ValueError("CEM requires at least one iteration")
            if cem_num_elites is None or not 1 <= cem_num_elites <= mpc_num_action_sequences:
                raise ValueError("CEM elite count must be between 1 and the candidate count")
            if cem_alpha is None or not 0 < cem_alpha <= 1:
                raise ValueError("CEM alpha must be in (0, 1]")

        # ensure the environment is state-based
        assert len(env.observation_space.shape) == 1
        assert len(env.action_space.shape) == 1

        self.ob_dim = env.observation_space.shape[0]
        self.ac_dim = env.action_space.shape[0]

        self.ensemble_size = ensemble_size
        self.dynamics_models = nn.ModuleList(
            [
                make_dynamics_model(
                    self.ob_dim,
                    self.ac_dim,
                )
                for _ in range(ensemble_size)
            ]
        )
        self.optimizer = make_optimizer(self.dynamics_models.parameters())
        self.loss_fn = nn.MSELoss()

        # keep track of statistics for both the model input (obs & act) and
        # output (obs delta)
        self.register_buffer(
            "obs_acs_mean", torch.zeros(self.ob_dim + self.ac_dim, device=ptu.device)
        )
        self.register_buffer(
            "obs_acs_std", torch.ones(self.ob_dim + self.ac_dim, device=ptu.device)
        )
        self.register_buffer(
            "obs_delta_mean", torch.zeros(self.ob_dim, device=ptu.device)
        )
        self.register_buffer(
            "obs_delta_std", torch.ones(self.ob_dim, device=ptu.device)
        )

    def update(self, i: int, obs: np.ndarray, acs: np.ndarray, next_obs: np.ndarray):
        """
        Update self.dynamics_models[i] using the given batch of data.

        Args:
            i: index of the dynamics model to update
            obs: (batch_size, ob_dim)
            acs: (batch_size, ac_dim)
            next_obs: (batch_size, ob_dim)
        """
        obs = ptu.from_numpy(obs)
        acs = ptu.from_numpy(acs)
        next_obs = ptu.from_numpy(next_obs)
        obs_acs = (torch.cat((obs, acs), dim=-1) - self.obs_acs_mean) / self.obs_acs_std
        target = (next_obs - obs - self.obs_delta_mean) / self.obs_delta_std
        loss = self.loss_fn(self.dynamics_models[i](obs_acs), target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        return ptu.to_numpy(loss)

    @torch.no_grad()
    def update_statistics(self, obs: np.ndarray, acs: np.ndarray, next_obs: np.ndarray):
        """
        Update the statistics used to normalize the inputs and outputs of the dynamics models.

        Args:
            obs: (n, ob_dim)
            acs: (n, ac_dim)
            next_obs: (n, ob_dim)
        """
        obs = ptu.from_numpy(obs)
        acs = ptu.from_numpy(acs)
        next_obs = ptu.from_numpy(next_obs)
        obs_acs = torch.cat((obs, acs), dim=-1)
        obs_delta = next_obs - obs
        self.obs_acs_mean.copy_(obs_acs.mean(dim=0))
        self.obs_acs_std.copy_(obs_acs.std(dim=0, unbiased=False).clamp_min(1e-6))
        self.obs_delta_mean.copy_(obs_delta.mean(dim=0))
        self.obs_delta_std.copy_(obs_delta.std(dim=0, unbiased=False).clamp_min(1e-6))

    @torch.no_grad()
    def get_dynamics_predictions(
        self, i: int, obs: np.ndarray, acs: np.ndarray
    ) -> np.ndarray:
        """
        Takes a batch of each current observation and action and outputs the
        predicted next observations from self.dynamics_models[i].

        Args:
            obs: (batch_size, ob_dim)
            acs: (batch_size, ac_dim)
        Returns: (batch_size, ob_dim)
        """
        obs = ptu.from_numpy(obs)
        acs = ptu.from_numpy(acs)
        obs_acs = (torch.cat((obs, acs), dim=-1) - self.obs_acs_mean) / self.obs_acs_std
        delta = self.dynamics_models[i](obs_acs) * self.obs_delta_std + self.obs_delta_mean
        pred_next_obs = obs + delta
        return ptu.to_numpy(pred_next_obs)

    def evaluate_action_sequences(self, obs: np.ndarray, action_sequences: np.ndarray):
        """
        Evaluate a batch of action sequences using the ensemble of dynamics models.

        Args:
            obs: starting observation, shape (ob_dim,)
            action_sequences: shape (mpc_num_action_sequences, horizon, ac_dim)
        Returns:
            sum_of_rewards: shape (mpc_num_action_sequences,)
        """
        num_sequences = action_sequences.shape[0]
        sum_of_rewards = np.zeros((self.ensemble_size, num_sequences), dtype=np.float64)
        obs = np.broadcast_to(obs, (num_sequences, self.ob_dim)).copy()
        model_obs = [obs] * self.ensemble_size
        for acs in action_sequences.swapaxes(0, 1):
            for i, obs in enumerate(model_obs):
                next_obs = self.get_dynamics_predictions(i, obs, acs)
                rewards, _ = self.env.get_reward(next_obs, acs)
                sum_of_rewards[i] += np.asarray(rewards).reshape(num_sequences)
                model_obs[i] = next_obs

        return sum_of_rewards.mean(axis=0)

    def get_action(self, obs: np.ndarray):
        """
        Choose the best action using model-predictive control.

        Args:
            obs: (ob_dim,)
        """
        # always start with uniformly random actions
        action_sequences = np.random.uniform(
            self.env.action_space.low,
            self.env.action_space.high,
            size=(self.mpc_num_action_sequences, self.mpc_horizon, self.ac_dim),
        ).astype(self.env.action_space.dtype)

        if self.mpc_strategy == "random":
            # evaluate each action sequence and return the best one
            rewards = self.evaluate_action_sequences(obs, action_sequences)
            assert rewards.shape == (self.mpc_num_action_sequences,)
            best_index = np.argmax(rewards)
            return action_sequences[best_index][0]
        elif self.mpc_strategy == "cem":
            elite_mean, elite_std = None, None
            low, high = self.env.action_space.low, self.env.action_space.high
            for iteration in range(self.cem_num_iters):
                if iteration > 0:
                    samples = np.random.normal(elite_mean, elite_std, action_sequences.shape)
                    action_sequences = np.clip(samples, low, high).astype(action_sequences.dtype)
                rewards = self.evaluate_action_sequences(obs, action_sequences)
                elite_indices = np.argpartition(rewards, -self.cem_num_elites)[-self.cem_num_elites:]
                elites = action_sequences[elite_indices]
                mean = elites.mean(axis=0)
                std = elites.std(axis=0)
                if iteration == 0:
                    elite_mean, elite_std = mean, std
                else:
                    alpha = self.cem_alpha
                    elite_mean = alpha * mean + (1 - alpha) * elite_mean
                    elite_std = alpha * std + (1 - alpha) * elite_std
                elite_std = np.maximum(elite_std, 1e-6)
            return np.clip(elite_mean[0], low, high)
        else:
            raise ValueError(f"Invalid MPC strategy '{self.mpc_strategy}'")
