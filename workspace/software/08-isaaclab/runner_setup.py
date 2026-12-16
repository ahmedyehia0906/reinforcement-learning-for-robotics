# SPDX-License-Identifier: Apache-2.0
"""rsl_rl runner for the BALA2 policy (shared by train_isaac.py and throughput.py)."""
from importlib import metadata

import numpy as np
import torch.nn as nn

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl.rl_cfg import RslRlMLPModelCfg
from rsl_rl.runners import OnPolicyRunner


def init_like_upstream(module, out_gain):
    """CleanRL layer_init: orthogonal(sqrt 2) hidden layers, zero bias, output layer gain out_gain."""
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    for k, m in enumerate(linears):
        nn.init.orthogonal_(m.weight, gain=out_gain if k == len(linears) - 1 else float(np.sqrt(2.0)))
        nn.init.zeros_(m.bias)


def build_runner(env, privileged, seed, horizon, epochs, mini_batches, lr, log_dir):
    runner_cfg = RslRlOnPolicyRunnerCfg(
        seed=seed, device="cuda:0", num_steps_per_env=horizon, max_iterations=1, save_interval=10**9,
        experiment_name="bala2", obs_groups={"actor": ["policy"], "critic": ["policy"] + (["privileged"] if privileged else [])},
        clip_actions=None, empirical_normalization=False,
        actor=RslRlMLPModelCfg(hidden_dims=[32, 32], activation="tanh", obs_normalization=False,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar")),
        critic=RslRlMLPModelCfg(hidden_dims=[32, 32], activation="tanh", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=epochs, num_mini_batches=mini_batches, learning_rate=lr, schedule="fixed",
            gamma=0.99, lam=0.95, entropy_coef=0.0, desired_kl=0.01, max_grad_norm=0.5, value_loss_coef=0.5,
            use_clipped_value_loss=False, clip_param=0.2),
    )
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(log_dir), device="cuda:0")
    init_like_upstream(runner.alg.actor.mlp, 0.01)
    init_like_upstream(runner.alg.critic.mlp, 1.0)
    return runner
