# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Checks for the two trainer changes:  python test_v2.py"""
import torch

import common  # noqa: F401
from asym_agent import AsymmetricAgent
from ppo_v2 import ACTOR_PREFIXES, ZeroInitAgent, clip_separately
from rl import ppo_trainer
from train import make_config


def build(cls, privileged):
    config = make_config(42, "privileged")
    torch.manual_seed(42)
    return cls(config, privileged)


def test_zero_init_changes_only_the_extra_inputs():
    for privileged in (True, False):
        old = build(AsymmetricAgent, privileged).state_dict()
        new = build(ZeroInitAgent, privileged).state_dict()
        for key in old:
            if privileged and key == "critic.0.weight":
                assert torch.equal(new[key][:, :4], old[key][:, :4])
                assert torch.count_nonzero(new[key][:, 4:]) == 0
            else:
                assert torch.equal(new[key], old[key]), key


def test_clipping_is_separate():
    agent = build(ZeroInitAgent, True)
    for name, p in agent.named_parameters():
        p.grad = torch.full_like(p, 100.0 if name.startswith("critic.") else 0.001)
    before = [p.grad.clone() for n, p in agent.named_parameters() if n.startswith(ACTOR_PREFIXES)]
    clip_separately(agent, 0.5)
    after = [p.grad for n, p in agent.named_parameters() if n.startswith(ACTOR_PREFIXES)]
    # A huge critic gradient must leave a small actor gradient untouched.
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    critic = torch.cat([p.grad.flatten() for n, p in agent.named_parameters() if n.startswith("critic.")])
    assert abs(float(critic.norm()) - 0.5) < 1e-4


if __name__ == "__main__":
    original = ppo_trainer.nn
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    assert ppo_trainer.nn is original
