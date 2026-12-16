# SPDX-License-Identifier: Apache-2.0
"""E1: throughput of the Isaac Lab env (pure simulation and full PPO training) for one env count; appends a JSON line
to results/throughput.jsonl. Phase 7 (all domain randomization on), privileged critic."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, required=True)
parser.add_argument("--horizon", type=int, default=24)
parser.add_argument("--phase", type=int, default=7)
parser.add_argument("--sim-steps", type=int, default=300)
parser.add_argument("--train-iters", type=int, default=6)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from bala2_env import Bala2Env, Bala2EnvCfg
from runner_setup import build_runner

HERE = Path(__file__).resolve().parent


def gpu_mem_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return float(out.split()[0])


res = {"num_envs": args.num_envs, "phase": args.phase, "horizon": args.horizon}
try:
    cfg = Bala2EnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.start_phase = args.phase
    cfg.privileged = True
    env_raw = Bala2Env(cfg)
    env_raw.reset()
    act = torch.zeros(args.num_envs, 2, device="cuda:0")
    for _ in range(30):
        env_raw.step(act.normal_())
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(args.sim_steps):
        env_raw.step(act.normal_())
    torch.cuda.synchronize()
    dt = time.time() - t
    res["sim_sps"] = args.num_envs * args.sim_steps / dt
    # same, without resets mattering: policy that does not fall is not available, so random actions include resets (as in training)
    env = RslRlVecEnvWrapper(env_raw, clip_actions=None)
    runner = build_runner(env, True, 0, args.horizon, 5, max(1, min(64, args.num_envs * args.horizon // 4096)), 3e-4, HERE / "runs/throughput_tmp")
    runner.learn(1)   # warm-up
    torch.cuda.synchronize()
    t = time.time()
    runner.learn(args.train_iters)
    torch.cuda.synchronize()
    dt = time.time() - t
    res["train_sps"] = args.num_envs * args.horizon * args.train_iters / dt
    res["train_iter_s"] = dt / args.train_iters
    res["torch_max_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    res["gpu_used_mb"] = gpu_mem_mb()
except Exception as e:  # out of memory etc.
    res["error"] = repr(e)[:300]
line = json.dumps(res)
print("RES", line, flush=True)
with open(HERE / "results/throughput.jsonl", "a") as f:
    f.write(line + "\n")
sys.stdout.flush()
os._exit(0)
