# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
The two changes under test, without editing upstream rl/ppo_trainer.py:

1. train_separate_clip(): runs upstream train() unchanged, except that its single call to
   nn.utils.clip_grad_norm_ clips the actor and the critic separately, each to max_grad_norm.
2. ZeroInitAgent: the privileged critic's first-layer weights on the 7 extra inputs start at zero.

Also a rollout and minibatch-loss copy of upstream train(), used only by grad_probe.py.
"""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import common  # noqa: F401
from asym_agent import ACTOR_OBS_SIZE, AsymmetricAgent
from rl import ppo_trainer

ACTOR_PREFIXES = ("actor_mean.", "actor_logstd")


class ZeroInitAgent(AsymmetricAgent):
    def __init__(self, config, privileged_critic: bool):
        super().__init__(config, privileged_critic)
        if privileged_critic:
            with torch.no_grad():
                self.critic[0].weight[:, ACTOR_OBS_SIZE:] = 0.0


def clip_separately(agent, max_norm):
    actor = [p for n, p in agent.named_parameters() if n.startswith(ACTOR_PREFIXES)]
    critic = [p for n, p in agent.named_parameters() if n.startswith("critic.")]
    assert len(actor) + len(critic) == len(list(agent.parameters()))
    nn.utils.clip_grad_norm_(actor, max_norm)
    nn.utils.clip_grad_norm_(critic, max_norm)


def train_separate_clip(config, envs, agent):
    calls = []

    def clip(_all_parameters, max_norm):
        calls.append(1)
        clip_separately(agent, max_norm)

    # Upstream looks up `nn.utils.clip_grad_norm_` in its module globals; swap only that for this call.
    original = ppo_trainer.nn
    ppo_trainer.nn = SimpleNamespace(
        Module=original.Module, Linear=original.Linear, Tanh=original.Tanh,
        Sequential=original.Sequential, Parameter=original.Parameter,
        utils=SimpleNamespace(clip_grad_norm_=clip),
    )
    try:
        result = ppo_trainer.train(config, envs=envs, agent=agent)
    finally:
        ppo_trainer.nn = original
    assert calls, "separate clipping was never called"
    return result


def collect_rollout(agent, envs, config, seed):
    """One rollout plus GAE, as in upstream train()."""
    shape = (config.num_steps, config.num_envs)
    obs = torch.zeros(shape + envs.single_observation_space.shape)
    actions = torch.zeros(shape + envs.single_action_space.shape)
    logprobs, rewards, dones, values = (torch.zeros(shape) for _ in range(4))
    next_obs = torch.Tensor(envs.reset(seed=seed)[0])
    next_done = torch.zeros(config.num_envs)
    for step in range(config.num_steps):
        obs[step], dones[step] = next_obs, next_done
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)
        values[step], actions[step], logprobs[step] = value.flatten(), action, logprob
        next_obs, reward, term, trunc, _ = envs.step(action.numpy())
        rewards[step] = torch.tensor(reward).view(-1)
        next_obs = torch.Tensor(next_obs)
        next_done = torch.Tensor(np.logical_or(term, trunc))
    with torch.no_grad():
        next_value = agent.get_value(next_obs).reshape(1, -1)
        advantages = torch.zeros_like(rewards)
        last = 0
        for t in reversed(range(config.num_steps)):
            if t == config.num_steps - 1:
                nonterminal, following = 1.0 - next_done, next_value
            else:
                nonterminal, following = 1.0 - dones[t + 1], values[t + 1]
            delta = rewards[t] + config.gamma * following * nonterminal - values[t]
            advantages[t] = last = delta + config.gamma * config.gae_lambda * nonterminal * last
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    return {"obs": flat(obs), "actions": flat(actions), "logprobs": flat(logprobs),
            "advantages": flat(advantages), "returns": flat(advantages + values), "values": flat(values)}


def minibatch_loss(agent, config, batch, index):
    """The loss of one minibatch, as in upstream train() (norm_adv and clip_vloss on)."""
    _, logprob, entropy, value = agent.get_action_and_value(batch["obs"][index], batch["actions"][index])
    ratio = (logprob - batch["logprobs"][index]).exp()
    adv = batch["advantages"][index]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg_loss = torch.max(-adv * ratio,
                        -adv * torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef)).mean()
    value = value.view(-1)
    returns, old = batch["returns"][index], batch["values"][index]
    clipped = old + torch.clamp(value - old, -config.value_clip, config.value_clip)
    v_loss = 0.5 * torch.max((value - returns) ** 2, (clipped - returns) ** 2).mean()
    return pg_loss - config.ent_coef * entropy.mean() + v_loss * config.vf_coef
