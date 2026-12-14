# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Asymmetric actor-critic with the same attribute names and methods as upstream Agent.

Fairness detail: orthogonal init draws random numbers in proportion to the layer size, so simply
building an 11-input critic would also change the actor's initial weights. Both variants therefore
build the networks exactly as upstream does (4-input critic, then actor); the privileged variant
then swaps in an 11-input critic under fork_rng, leaving the global RNG stream untouched.
"""
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

import common  # noqa: F401
from rl.ppo_trainer import build_mlp

ACTOR_OBS_SIZE = 4
FULL_OBS_SIZE = 11
ACTION_SIZE = 2


class AsymmetricAgent(nn.Module):
    def __init__(self, config, privileged_critic: bool):
        super().__init__()
        self.privileged_critic = privileged_critic

        def make_critic(n_inputs):
            return build_mlp(n_inputs, 1, config.critic_hidden_layers,
                             config.critic_hidden_size, output_std=1.0)

        self.critic = make_critic(ACTOR_OBS_SIZE)
        self.actor_mean = build_mlp(ACTOR_OBS_SIZE, ACTION_SIZE, config.actor_hidden_layers,
                                    config.actor_hidden_size, output_std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, ACTION_SIZE))

        if privileged_critic:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed + 10_000)
                self.critic = make_critic(FULL_OBS_SIZE)

    def get_value(self, x):
        return self.critic(x if self.privileged_critic else x[:, :ACTOR_OBS_SIZE])

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x[:, :ACTOR_OBS_SIZE])
        std = torch.exp(self.actor_logstd.expand_as(action_mean))
        probs = Normal(action_mean, std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.get_value(x)
