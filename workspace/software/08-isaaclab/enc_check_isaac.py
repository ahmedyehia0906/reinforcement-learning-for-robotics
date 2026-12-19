# SPDX-License-Identifier: Apache-2.0
"""Checks of the firmware-faithful options of Bala2Env: encoder counts, output filter, action-change and pitch-rate penalties."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--window", type=int, required=True)
parser.add_argument("--alpha", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import math
import torch
from bala2_env import Bala2Env, Bala2EnvCfg, ENC_TICK

for N, alpha in ((args.window, args.alpha),):   # one environment per process
    cfg = Bala2EnvCfg()
    cfg.scene.num_envs = 64
    cfg.start_phase = 7
    cfg.privileged = False
    cfg.enc_window, cfg.act_alpha = N, alpha
    cfg.action_rate_coef, cfg.pitch_rate_coef = 0.05, 0.02
    env = Bala2Env(cfg)
    env.reset()
    gen = torch.Generator(device=env.device).manual_seed(0)
    levels, err, steps_alive = [], [], 0
    filt_ok, last_filt = True, torch.zeros(64, 2, device=env.device)
    rew_sum = 0.0
    for t in range(400):
        a = torch.randn(64, 2, device=env.device, generator=gen).clamp(-1, 1) * 0.3
        obs, rew, term, trunc, _ = env.step(a)
        w = obs["policy"][:, 2:]
        counts_per_window = w * N * env.dt / ENC_TICK
        levels.append((counts_per_window - counts_per_window.round()).abs().max().item())
        err.append((w - env.robot.data.joint_vel[:, :2]).abs().mean().item())
        # the filter: f_t = alpha f_{t-1} + (1 - alpha) a_t for envs that did not reset this step
        if alpha > 0.0:
            alive = ~(term | trunc)
            expect = alpha * last_filt + (1 - alpha) * a
            if t > 0 and alive.any():
                filt_ok &= bool((env.act_filt[alive] - expect[alive]).abs().max() < 1e-5)
            last_filt = env.act_filt.clone()
        rew_sum += rew.mean().item()
    print(f"N={N} alpha={alpha}: max distance of velocity*N*dt/tick from a whole number {max(levels):.2e}; "
          f"mean |encoder velocity - true joint velocity| {sum(err) / len(err):.2f} rad/s (one count = {ENC_TICK / (N * env.dt):.2f}); "
          f"filter matches formula: {filt_ok}; mean reward {rew_sum / 400:.4f}", flush=True)
    env.close()
import os
os._exit(0)
