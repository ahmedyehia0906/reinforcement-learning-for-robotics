# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Isaac-side evaluation of actors (the same grid as the MuJoCo evaluation, run inside Isaac Lab): motor gain 0.4-1.0 x
chassis mass 0.7-1.3, 20 episodes per cell, 2000 steps, phase-7 domain randomization otherwise, deterministic actor.
Takes actor checkpoints (.pt from train_isaac.py) and writes one JSON with the grid per actor.

    python eval_isaac.py --actors runs/isaac/a/phase7_actor.pt runs/isaac/b/phase7_actor.pt --out results/isaac_eval.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--actors", nargs="+", required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--seed", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app
import numpy as np
import torch
import torch.nn as nn

from bala2_env import Bala2Env, Bala2EnvCfg

GAINS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MASSES = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
cells = [(g, m) for g in GAINS for m in MASSES]
n_envs = len(cells) * args.episodes
cfg = Bala2EnvCfg()
cfg.scene.num_envs = n_envs
cfg.start_phase = 7
cfg.privileged = False
cfg.seed = args.seed
env = Bala2Env(cfg)
dev = env.device
env.gain_override = torch.tensor([g for g, _ in cells for _ in range(args.episodes)], device=dev, dtype=torch.float32)
env.mass_override = torch.tensor([m for _, m in cells for _ in range(args.episodes)], device=dev, dtype=torch.float32)


def load_actor(path):
    if str(path).endswith(".h"):
        from actor_np import HeaderActor
        h = HeaderActor(path)
        net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)).to(dev)
        for dst, w, b in zip([net[0], net[2], net[4]], h.w, h.b):
            dst.weight.data.copy_(torch.tensor(w)); dst.bias.data.copy_(torch.tensor(b))
        return net
    state = torch.load(path, map_location=dev, weights_only=True)
    keys = [k for k in state if k.startswith("mlp.") and k.endswith("weight")]
    net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)).to(dev)
    for dst, k in zip([net[0], net[2], net[4]], sorted(keys, key=lambda x: int(x.split(".")[1]))):
        dst.weight.data.copy_(state[k]); dst.bias.data.copy_(state[k.replace("weight", "bias")])
    return net


results = {}
for path in args.actors:
    net = load_actor(path)
    torch.manual_seed(args.seed)
    obs, _ = env.reset()
    fell = torch.zeros(n_envs, dtype=torch.bool, device=dev)
    act_abs = torch.zeros(n_envs, device=dev)
    for step in range(args.steps):
        with torch.no_grad():
            a = net(obs["policy"])
        obs, _, term, _, _ = env.step(a)
        fell |= term
        act_abs += a.abs().mean(-1)
    pos = (env.robot.data.root_link_pos_w - env.scene.env_origins)[:, :2].norm(dim=-1)
    drift = torch.where(fell, torch.full_like(pos, float('nan')), pos).view(len(GAINS), len(MASSES), args.episodes)
    rate = fell.float().view(len(GAINS), len(MASSES), args.episodes).mean(-1).cpu().numpy()
    g = np.array(GAINS)[:, None]; m = np.array(MASSES)[None, :]
    inr = (g >= 0.6) & (m >= 0.8 - 1e-9) & (m <= 1.2 + 1e-9)
    results[path] = {"grid": rate.tolist(), "whole": float(rate.mean()), "in_range": float(rate[inr].mean()),
                     "gain06": float(rate[GAINS.index(0.6)].mean()),
                     "drift_m": float(np.nanmean(drift.cpu().numpy())), "mean_abs_action": float((act_abs / args.steps).mean())}
    print("RES", path, "whole %.3f in-range %.3f gain0.6 %.3f drift %.2f m |a| %.3f" % (results[path]["whole"], results[path]["in_range"], results[path]["gain06"], results[path]["drift_m"], results[path]["mean_abs_action"]), flush=True)
    args.out.write_text(json.dumps({"gains": GAINS, "masses": MASSES, "episodes": args.episodes, "steps": args.steps, "results": results}))
sys.stdout.flush()
os._exit(0)
