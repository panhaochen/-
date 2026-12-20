import unittest

import numpy as np
import torch
from torch import nn

from sjtuRL2026.agents.awac_agent import AWACAgent
from sjtuRL2026.agents.cql_agent import CQLAgent
from sjtuRL2026.agents.dqn_agent import DQNAgent
from sjtuRL2026.agents.iql_agent import IQLAgent
from sjtuRL2026.infrastructure import pytorch_util as ptu


class ConstantPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.log(torch.tensor([0.25, 0.75])))

    def forward(self, observations):
        return torch.distributions.Categorical(logits=self.logits.expand(len(observations), -1))


class OfflineAgentTests(unittest.TestCase):
    def setUp(self):
        ptu.init_gpu(False)
        torch.manual_seed(1)
        self.kwargs = dict(
            observation_shape=(2,), num_actions=2,
            make_critic=lambda shape, n: nn.Linear(2, n, bias=False),
            make_optimizer=lambda p: torch.optim.SGD(p, lr=0.01),
            make_lr_schedule=lambda o: torch.optim.lr_scheduler.ConstantLR(o, factor=1.),
            discount=0.9, target_update_period=2, use_double_q=True,
        )
        self.actor_kwargs = dict(
            make_actor=lambda shape, n: ConstantPolicy(),
            make_actor_optimizer=lambda p: torch.optim.SGD(p, lr=0.01), temperature=1.,
        )
        self.obs = torch.tensor([[1., 0.], [1., 0.]])
        self.actions = torch.tensor([0, 1])
        self.rewards = torch.tensor([1., 2.])
        self.dones = torch.tensor([0., 1.])

    def initialize(self, agent):
        with torch.no_grad():
            agent.critic.weight.copy_(torch.tensor([[2., 0.], [1., 0.]]))
            agent.target_critic.weight.copy_(torch.tensor([[1., 0.], [3., 0.]]))
        return agent

    def batch(self):
        return self.obs, self.actions, self.rewards, self.obs, self.dones

    def test_cql_zero_alpha_matches_dqn_loss_and_gradient(self):
        dqn = self.initialize(DQNAgent(**self.kwargs))
        cql = self.initialize(CQLAgent(cql_alpha=0., **self.kwargs))
        first = dqn.compute_critic_loss(*self.batch())[0]
        second = cql.compute_critic_loss(*self.batch())[0]
        self.assertAlmostEqual(first.item(), 0.505, places=5)
        torch.testing.assert_close(first, second)
        first.backward()
        second.backward()
        torch.testing.assert_close(dqn.critic.weight.grad, cql.critic.weight.grad)

    def test_cql_temperature_and_data_action_penalty(self):
        agent = self.initialize(CQLAgent(cql_alpha=0.5, cql_temperature=2., **self.kwargs))
        loss, metrics, _ = agent.compute_critic_loss(*self.batch())
        # Both rows have Q=[2,1]; the dataset actions average to Q=1.5.
        expected_penalty = 2 * np.log(np.exp(1.) + np.exp(0.5)) - 1.5
        self.assertAlmostEqual(metrics['cql_loss'], expected_penalty, places=5)
        self.assertAlmostEqual(loss.item(), 0.505 + 0.5 * expected_penalty, places=5)

    def test_awac_policy_backup_and_advantages(self):
        agent = self.initialize(AWACAgent(**self.kwargs, **self.actor_kwargs))
        loss, _, _ = agent.compute_critic_loss(*self.batch())
        # Next value is 0.25*1+0.75*3=2.5; terminal backup is reward only.
        self.assertAlmostEqual(loss.item(), 1.28125, places=5)
        torch.testing.assert_close(agent.compute_advantage(self.obs, self.actions), torch.tensor([.75, -.25]))
        agent.update_actor(self.obs, self.actions)
        self.assertIsNone(agent.critic.weight.grad)
        self.assertIsNotNone(agent.actor.logits.grad)

    def test_actor_controls_awac_and_iql_actions(self):
        for cls in (AWACAgent, IQLAgent):
            extra = {} if cls is AWACAgent else self.value_kwargs()
            agent = self.initialize(cls(**self.kwargs, **self.actor_kwargs, **extra))
            with torch.no_grad():
                agent.actor.logits.copy_(torch.tensor([-1000., 1000.]))
            self.assertEqual(agent.get_action(np.array([1., 0.])), 1)

    @staticmethod
    def value_kwargs():
        return dict(make_value_critic=lambda shape: nn.Linear(2, 1, bias=False),
                    make_value_critic_optimizer=lambda p: torch.optim.SGD(p, lr=.01), expectile=.8)

    def test_iql_expectile_and_value_backup(self):
        agent = self.initialize(IQLAgent(**self.kwargs, **self.actor_kwargs, **self.value_kwargs()))
        with torch.no_grad():
            agent.value_critic.weight.zero_()
            agent.target_value_critic.weight.copy_(torch.tensor([[3., 0.]]))
        loss = agent.iql_expectile_loss(.8, torch.zeros(2), torch.tensor([2., -2.]))
        self.assertAlmostEqual(loss.item(), 2., places=5)
        self.assertAlmostEqual(agent.update_q(*self.batch())['q_loss'], 1.945, places=5)
        self.assertIsNone(agent.target_value_critic.weight.grad)
        self.assertAlmostEqual(agent.update_v(self.obs, self.actions)['v_loss'], 4., places=5)
        self.assertIsNone(agent.target_critic.weight.grad)


if __name__ == '__main__':
    unittest.main()
