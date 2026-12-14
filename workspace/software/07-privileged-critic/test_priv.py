# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Run before any long training:  python test_priv.py"""
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

import common
from asym_agent import AsymmetricAgent
from balance_bot_env_priv import BalanceBotEnv, PrivilegedBalanceBotEnv
from policy import actor_from_checkpoint, c_parity
from rl.onnx_actor_to_c import export_onnx_actor_to_c
from rl.ppo_trainer import Agent, export_actor_onnx
from train import final_dr, make_config, make_envs


def build(privileged, seed=42):
    config = make_config(seed, "privileged" if privileged else "baseline")
    torch.manual_seed(seed)
    return config, AsymmetricAgent(config, privileged)


def test_actor_isolation_and_critic_inputs():
    x = torch.randn(16, 11)
    other_priv = x.clone()
    other_priv[:, 4:] = torch.randn(16, 7)
    other_actor = x.clone()
    other_actor[:, :4] = torch.randn(16, 4)
    for privileged in (True, False):
        _, agent = build(privileged)
        with torch.no_grad():
            assert torch.equal(agent.actor_mean(x[:, :4]), agent.actor_mean(other_priv[:, :4]))
            a = torch.zeros(16, 2)
            _, logp, _, value = agent.get_action_and_value(x, a)
            _, logp_p, _, value_p = agent.get_action_and_value(other_priv, a)
            _, logp_a, _, _ = agent.get_action_and_value(other_actor, a)
        assert torch.equal(logp, logp_p)
        assert not torch.equal(logp, logp_a)
        assert torch.equal(value, value_p) != privileged


def test_baseline_matches_upstream_agent():
    config, _ = build(False)

    class FourDim:
        single_observation_space = type("S", (), {"shape": (4,)})
        single_action_space = type("S", (), {"shape": (2,)})

    torch.manual_seed(config.seed)
    upstream = Agent(FourDim, config)
    after_upstream = torch.rand(8)
    _, mine = build(False)
    after_mine = torch.rand(8)
    assert torch.equal(after_upstream, after_mine), "RNG stream differs"
    assert upstream.state_dict().keys() == mine.state_dict().keys()
    for key, value in upstream.state_dict().items():
        assert torch.equal(value, mine.state_dict()[key]), key
    _, priv = build(True)
    assert torch.equal(torch.rand(8), after_upstream), "privileged RNG stream differs"
    for key, value in mine.state_dict().items():
        if not key.startswith("critic."):
            assert torch.equal(value, priv.state_dict()[key]), key


def test_env_matches_chapter_04():
    kwargs = dict(mjcf_path=common.MJCF_PATH, pitch_penalty_coef=0.5, action_penalty_coef=0.01,
                  position_penalty_coef=0.001, yaw_penalty_coef=0.1)
    old = BalanceBotEnv(domain_rand=final_dr(), **kwargs)
    new = PrivilegedBalanceBotEnv(domain_rand=final_dr(), **kwargs)
    a, _ = old.reset(seed=42)
    b, _ = new.reset(seed=42)
    np.testing.assert_array_equal(a, b[:4])
    rng = np.random.default_rng(0)
    resets = 0
    for _ in range(1000):
        action = rng.uniform(-1, 1, 2).astype(np.float32)
        a, r_a, term_a, trunc_a, _ = old.step(action.copy())
        b, r_b, term_b, trunc_b, _ = new.step(action.copy())
        np.testing.assert_array_equal(a, b[:4])
        assert (r_a, term_a, trunc_a) == (r_b, term_b, trunc_b)
        assert b.shape == (11,) and np.all(np.abs(b[4:]) <= 5.0)
        if term_a or trunc_a:
            resets += 1
            a, _ = old.reset()
            b, _ = new.reset()
            np.testing.assert_array_equal(a, b[:4])
    print(f"  ({resets} resets covered)")


def test_export_and_c_parity():
    _, agent = build(True)
    # Stand in for a trained network: the ONNX exporter drops biases that are exactly zero.
    with torch.no_grad():
        for p in agent.actor_mean.parameters():
            p.add_(0.05 * torch.randn_like(p))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        checkpoint = tmp / "model.cleanrl_model"
        torch.save(agent.state_dict(), checkpoint)
        export_actor_onnx(checkpoint, tmp / "actor.onnx", obs_size=4, action_size=2,
                          num_hidden_layers=2, hidden_layer_size=32)
        export_onnx_actor_to_c(tmp / "actor.onnx", tmp / "actor.h")
        new = (tmp / "actor.h").read_text()
        old = (common.FIRMWARE_SKETCH / "actor.h").read_text()
        for pattern in (r"#define ACTOR_OBS_SIZE\s+(\d+)", r"#define ACTOR_ACTION_SIZE\s+(\d+)",
                        r"#define ACTOR_NUM_LAYERS\s+(\d+)", r"static inline void actor_forward\(.*?\)"):
            assert re.search(pattern, new).group(0).split() == re.search(pattern, old).group(0).split()
        error = c_parity(tmp / "actor.h", actor_from_checkpoint(checkpoint))
        print(f"  max abs C/PyTorch error: {error:.2e}")
        assert error < 1e-5


def test_env_count():
    envs = make_envs()
    assert envs.num_envs == 8 and envs.single_observation_space.shape == (11,)
    envs.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
