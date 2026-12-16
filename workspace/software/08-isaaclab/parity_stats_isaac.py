# SPDX-License-Identifier: Apache-2.0
"""Isaac Lab side of the statistical parity check (same protocol as parity_stats_mujoco.py)."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--decimation", type=int, default=1)
parser.add_argument("--dt", type=float, default=0.005)
parser.add_argument("--tag", default="")
parser.add_argument("--wheels", default="cylinder")
parser.add_argument("--stale", action="store_true")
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
N, STEPS, PUSH_I, PUSH_N = 128, 2000, 400, 0.3
mj = np.load(HERE / "results/parity_stats_mujoco.npz")
kicks = torch.tensor(np.tile(mj["kicks"], 2), dtype=torch.float32, device="cuda:0")

cfg = Bala2EnvCfg()
cfg.scene.num_envs = 2 * N
cfg.start_phase = 1
cfg.privileged = False
cfg.decimation = args.decimation
cfg.sim.dt = args.dt
from bala2_asset import make_cfg
cfg.robot = make_cfg(args.wheels).replace(prim_path="/World/envs/env_.*/Robot")
env = Bala2Env(cfg)
env.kick_override = kicks
env.stale_sensors = args.stale
actors = [HeaderActor(p) for _, p in ACTORS]
obs, _ = env.reset()
o = obs["policy"].cpu().numpy()
n = 2 * N
P = np.full((n, STEPS), np.nan); R = P.copy(); W = np.full((n, STEPS, 2), np.nan); A = W.copy(); X = P.copy()
alive = np.ones(n, bool); fell = np.zeros(n, bool)
from isaaclab.utils.math import quat_apply_inverse
PERR = P.copy(); AERR = P.copy()
for i in range(STEPS):
    a = np.concatenate([np.clip(actors[k](o[k * N:(k + 1) * N]), -1, 1) for k in range(2)])
    env.push_override = torch.zeros(n, 3, device=env.device)
    if i == PUSH_I:
        env.push_override[:, 0] = PUSH_N
    obs, rew, term, trunc, _ = env.step(torch.tensor(a, dtype=torch.float32, device=env.device))
    o_new = obs["policy"].cpu().numpy()
    t = term.cpu().numpy()
    pos = (env.robot.data.root_link_pos_w - env.scene.env_origins)[:, 0].cpu().numpy()
    # record the pre-reset observation of this step (env._get_dones stored it) for envs still alive
    pre = env.noisy_pitch.cpu().numpy()
    for e in np.where(alive)[0]:
        if t[e]:
            fell[e] = True; alive[e] = False
        else:
            P[e, i], R[e, i], W[e, i], A[e, i], X[e, i] = o_new[e, 0], o_new[e, 1], o_new[e, 2:4], a[e], pos[e]
    q = env.robot.data.root_link_quat_w
    up_b = quat_apply_inverse(q, torch.tensor([[0.0, 0.0, 1.0]], device=q.device).repeat(n, 1))
    ptrue = (-torch.atan2(up_b[:, 0], up_b[:, 2])).cpu().numpy()
    PERR[:, i] = o_new[:, 0] - ptrue
    o = o_new
res = {"kicks": mj["kicks"]}
for k, (name, _) in enumerate(ACTORS):
    sl = slice(k * N, (k + 1) * N)
    for key, v in (("pitch", P), ("rate", R), ("wheel", W), ("action", A), ("x", X), ("fell", fell)):
        res[f"{name}/{key}"] = v[sl]
    print("RES", name, "falls", fell[sl].mean(), "rms pitch", np.sqrt(np.nanmean(P[sl] ** 2)))
res['perr'] = PERR
print('RES filter error (obs pitch - true): mean %.4f std %.4f' % (np.nanmean(PERR[:, :400]), np.nanstd(PERR[:, :400])))
np.savez(HERE / f"results/parity_stats_isaac{args.tag}.npz", **res)
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
