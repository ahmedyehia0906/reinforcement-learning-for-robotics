# SPDX-License-Identifier: Apache-2.0
"""Isaac Lab side of the parity check: same closed loops as parity_mujoco.py, then an open-loop replay of the MuJoCo
action sequence. Writes results/parity_isaac.npz."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--decimation", type=int, default=1)
parser.add_argument("--dt", type=float, default=0.005)
parser.add_argument("--tag", default="")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch
from bala2_env import Bala2Env, Bala2EnvCfg
from actor_np import HeaderActor

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent
ACTORS = [("deployed", SOFT / "04-domain-randomization/balance_bot_fixes/actor.h"),
          ("baseline_v2_s43", SOFT / "07-privileged-critic/policies/baseline_v2_s43_actor.h")]
KICK, PUSH_N, PUSH_I, STEPS = 0.3, 0.3, 400, 2000

cfg = Bala2EnvCfg()
cfg.scene.num_envs = 2
cfg.start_phase = 1
cfg.privileged = False
cfg.decimation = args.decimation
cfg.sim.dt = args.dt
env = Bala2Env(cfg)
env.kick_override = KICK
actors = [HeaderActor(p) for _, p in ACTORS]


def pitch_true(quat):
    from isaaclab.utils.math import quat_apply_inverse
    up_b = quat_apply_inverse(quat, torch.tensor([0.0, 0.0, 1.0], device=quat.device).repeat(quat.shape[0], 1))
    return (-torch.atan2(up_b[:, 0], up_b[:, 2])).cpu().numpy()


def rollout(open_loop=None):
    obs, _ = env.reset()
    o = obs["policy"].cpu().numpy()
    log = {k: [] for k in ("obs", "act", "pitch", "x", "wheel_true")}
    for i in range(STEPS):
        if open_loop is None:
            a = np.stack([np.clip(actors[k](o[k]), -1, 1) for k in range(2)])
        else:
            a = open_loop[i]
        env.push_override = torch.zeros(2, 3, device=env.device)
        if i == PUSH_I:
            env.push_override[:, 0] = PUSH_N
        if open_loop is not None:
            env.action_override = torch.tensor(a, dtype=torch.float32, device=env.device)
        obs, rew, term, trunc, _ = env.step(torch.tensor(a, dtype=torch.float32, device=env.device))
        o = obs["policy"].cpu().numpy()
        log["obs"].append(o.copy()); log["act"].append(np.array(a))
        log["pitch"].append(pitch_true(env.c_quat)); log["x"].append((env.robot.data.root_link_pos_w - env.scene.env_origins)[:, 0].cpu().numpy())
        log["wheel_true"].append(env.robot.data.joint_vel[:, :2].cpu().numpy())
        if term.any():
            print("terminated at step", i, term.cpu().numpy())
    return {k: np.array(v) for k, v in log.items()}


out = {}
closed = rollout()
for k, (name, _) in enumerate(ACTORS):
    for key, v in closed.items():
        out[f"{name}/{key}"] = v[:, k]
    print(name, "closed loop: max |pitch| %.3f" % np.abs(closed["pitch"][:, k]).max(), "final x %.3f" % closed["x"][-1, k])
mj = np.load(HERE / "results/parity_mujoco.npz")
seq = np.stack([mj["deployed/act"], mj["baseline_v2_s43/act"]], axis=1)   # (steps, 2 envs, 2)
env.action_override = None
op = rollout(open_loop=seq)
for k, (name, _) in enumerate(ACTORS):
    for key, v in op.items():
        out[f"{name}/open_{key}"] = v[:, k]
np.savez(HERE / f"results/parity_isaac{args.tag}.npz", **out)
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
