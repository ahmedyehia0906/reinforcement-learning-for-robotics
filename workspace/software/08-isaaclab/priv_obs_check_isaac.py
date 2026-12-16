# SPDX-License-Identifier: Apache-2.0
"""Isaac side of the privileged-observation check (same protocol as priv_obs_check_mujoco.py)."""
import argparse, os, sys
from pathlib import Path
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(parser); args = parser.parse_args(); args.headless = True
app = AppLauncher(args).app
import numpy as np, torch
from bala2_env import Bala2Env, Bala2EnvCfg
from actor_np import HeaderActor
HERE = Path(__file__).resolve().parent
actor = HeaderActor(HERE.parent / "04-domain-randomization/balance_bot_fixes/actor.h")
kicks = torch.tensor(np.random.default_rng(0).uniform(-0.5, 0.5, 128)[:64], dtype=torch.float32, device="cuda:0")
cfg = Bala2EnvCfg(); cfg.scene.num_envs = 64; cfg.start_phase = 1; cfg.privileged = True
env = Bala2Env(cfg); env.kick_override = kicks
obs, _ = env.reset()
P = np.zeros((64, 2000, 7))
for i in range(2000):
    a = np.clip(actor(obs["policy"].cpu().numpy()), -1, 1)
    env.push_override = torch.zeros(64, 3, device="cuda:0")
    if i == 400:
        env.push_override[:, 0] = 0.3
    obs, _, term, _, _ = env.step(torch.tensor(a, dtype=torch.float32, device="cuda:0"))
    P[:, i] = obs["privileged"].cpu().numpy()
mj = np.load(HERE / "results/priv_obs_mujoco.npz")["P"]
names = ["x/0.5", "y/0.5", "forward vel", "yaw rate/2", "mass", "friction", "gain"]
print("RES dim, MuJoCo rms, Isaac rms, MuJoCo std over episodes at 2000, Isaac")
for k, n in enumerate(names):
    print("RES", n, "%.4f" % np.sqrt((mj[:, :, k] ** 2).mean()), "%.4f" % np.sqrt((P[:, :, k] ** 2).mean()), flush=True)
sys.stdout.flush(); os._exit(0)
