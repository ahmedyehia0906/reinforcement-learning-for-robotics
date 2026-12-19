# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Train the BALA2 policy in Isaac Lab with rsl_rl: the same 7-phase curriculum as 04-domain-randomization /
07-privileged-critic (4M env steps per phase by default), a 4 -> 32 -> 32 -> 2 tanh actor with a state-independent
Gaussian std, and a 2 x 32 tanh critic that sees either the 4 actor inputs (baseline) or those plus the 7 privileged
values (privileged).

    python train_isaac.py --variant privileged --seed 42 --num-envs 1024 --out runs/isaac/privileged_s42

Writes into --out: phase{p}_actor.pt / .onnx / actor_phase{p}.h, snapshots in snaps/ (for time-to-solution),
progress.csv (one row per chunk of iterations, with wall-clock time) and, at the end, actor.h (= phase 7).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=["baseline", "privileged"], required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num-envs", type=int, default=1024)
parser.add_argument("--horizon", type=int, default=24, help="steps per env per PPO iteration")
parser.add_argument("--steps-per-phase", type=float, default=4e6, help="env steps per curriculum phase")
parser.add_argument("--phases", type=int, default=7)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--mini-batches", type=int, default=0, help="PPO minibatches per epoch (0 = derive from --mb-size)")
parser.add_argument("--mb-size", type=int, default=6144, help="target samples per minibatch")
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--snapshots-per-phase", type=int, default=4)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
parser.add_argument("--enc-window", type=int, default=0, help="wheel velocity from encoder counts over N steps (0 = smooth velocity, the original)")
parser.add_argument("--act-alpha", type=float, default=0.0, help="output low-pass in the loop (0 = off)")
parser.add_argument("--action-rate-coef", type=float, default=0.0, help="reward penalty on the change of the policy output")
parser.add_argument("--pitch-rate-coef", type=float, default=0.0, help="reward penalty on the pitch rate above --pitch-rate-thr")
parser.add_argument("--pitch-rate-thr", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch
import torch.nn as nn

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from bala2_env import Bala2Env, Bala2EnvCfg
from export_actor import export_actor
from runner_setup import build_runner

out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "snaps").mkdir(exist_ok=True)

torch.manual_seed(args.seed)
np.random.seed(args.seed)

cfg = Bala2EnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.start_phase = 1
cfg.privileged = args.variant == "privileged"
cfg.seed = args.seed
cfg.enc_window, cfg.act_alpha = args.enc_window, args.act_alpha
cfg.action_rate_coef, cfg.pitch_rate_coef, cfg.pitch_rate_thr = args.action_rate_coef, args.pitch_rate_coef, args.pitch_rate_thr
env_raw = Bala2Env(cfg)
env = RslRlVecEnvWrapper(env_raw, clip_actions=None)

mini_batches = args.mini_batches or max(1, round(args.num_envs * args.horizon / args.mb_size))
runner = build_runner(env, cfg.privileged, args.seed, args.horizon, args.epochs, mini_batches, args.lr, out / "tb")
print("PPO", dict(num_envs=args.num_envs, horizon=args.horizon, epochs=args.epochs, mini_batches=mini_batches, samples_per_minibatch=args.num_envs * args.horizon // mini_batches), flush=True)

# per-phase linear learning-rate annealing to 0 (upstream anneal_lr=True restarts it every phase)
state = {"it": 0, "iters": 1}
orig_update = runner.alg.update


def annealed_update(*a, **k):
    lr = args.lr * (1.0 - state["it"] / state["iters"])
    for g in runner.alg.optimizer.param_groups:
        g["lr"] = lr
    runner.alg.learning_rate = lr
    state["it"] += 1
    return orig_update(*a, **k)


runner.alg.update = annealed_update

steps_per_phase = args.steps_per_phase if not args.smoke else args.num_envs * args.horizon * 4
iters_per_phase = int(np.ceil(steps_per_phase / (args.num_envs * args.horizon)))
chunk = max(1, iters_per_phase // args.snapshots_per_phase)
t0 = time.time()
rows = ["phase,iteration,env_steps,wall_s,episodes,mean_return,mean_length,fall_fraction,action_std"]
total_iters = 0
for phase in range(1, args.phases + 1):
    env_raw.set_phase(phase)
    state["it"], state["iters"] = 0, iters_per_phase
    done_iters = 0
    while done_iters < iters_per_phase:
        n = min(chunk, iters_per_phase - done_iters)
        runner.learn(n, init_at_random_ep_len=(phase == 1 and done_iters == 0))
        done_iters += n
        total_iters += n
        st = env_raw.consume_stats()
        std = float(runner.alg.get_policy().output_std.mean()) if hasattr(runner.alg.get_policy(), "output_std") else float("nan")
        rows.append(f"{phase},{total_iters},{total_iters * args.num_envs * args.horizon},{time.time() - t0:.1f},{st['episodes']},"
                    f"{st['mean_return']:.2f},{st['mean_length']:.1f},{st['fall_fraction']:.3f},{std:.3f}")
        print("PROGRESS", rows[-1], flush=True)
        (out / "progress.csv").write_text("\n".join(rows) + "\n")
        torch.save(runner.alg.actor.state_dict(), out / "snaps" / f"it{total_iters:06d}_t{int(time.time() - t0):06d}_p{phase}.pt")
    torch.save(runner.alg.actor.state_dict(), out / f"phase{phase}_actor.pt")
    export_actor(runner.alg.actor, out / f"phase{phase}", header_name=f"actor_phase{phase}.h")
    print(f"PHASE {phase} DONE wall {time.time() - t0:.0f}s", flush=True)

export_actor(runner.alg.actor, out, header_name="actor.h")
(out / "timings.json").write_text(json.dumps({"wall_s": time.time() - t0, "num_envs": args.num_envs, "horizon": args.horizon, "epochs": args.epochs, "mini_batches": mini_batches,
                                              "iters_per_phase": iters_per_phase, "variant": args.variant, "seed": args.seed,
                                              "enc_window": args.enc_window, "act_alpha": args.act_alpha, "action_rate_coef": args.action_rate_coef,
                                              "pitch_rate_coef": args.pitch_rate_coef, "pitch_rate_thr": args.pitch_rate_thr}))
(out / "DONE").write_text("ok")
print("DONE", time.time() - t0, flush=True)
sys.stdout.flush()
os._exit(0)
