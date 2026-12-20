from typing import Sequence, Callable, Tuple, Optional

import torch
from torch import nn

import numpy as np

import sjtuRL2026.infrastructure.pytorch_util as ptu
from sjtuRL2026.agents.dqn_agent import DQNAgent


class CQLAgent(DQNAgent):
    def __init__(
        self,
        observation_shape: Sequence[int],
        num_actions: int,
        cql_alpha: float,
        cql_temperature: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            observation_shape=observation_shape, num_actions=num_actions, **kwargs
        )
        self.cql_alpha = cql_alpha
        self.cql_temperature = cql_temperature

    def compute_critic_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: bool,
    ) -> Tuple[torch.Tensor, dict, dict]:
        loss, metrics, variables = super().compute_critic_loss(
            obs,
            action,
            reward,
            next_obs,
            done,
        )

        temperature = self.cql_temperature
        conservative_loss = (
            temperature * torch.logsumexp(variables["qa_values"] / temperature, dim=1)
            - variables["q_values"]
        ).mean()
        loss = loss + self.cql_alpha * conservative_loss
        metrics["cql_loss"] = conservative_loss.item()
        metrics["critic_loss"] = loss.item()

        return loss, metrics, variables
