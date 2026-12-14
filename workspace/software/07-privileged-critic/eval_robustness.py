# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Headless, deterministic robustness evaluation of 4-input actors.

    python eval_robustness.py --jobs 6 [--deployed path/to/actor.h_or_.cleanrl_model]

Every policy sees the same evaluation seeds. All tests use the phase-7 domain randomization,
changed only as noted for each test. Raw numbers go to results/eval.json.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

import common
from balance_bot_env_priv import BalanceBotEnv
from policy import NumpyActor, actor_from_checkpoint, actor_from_header
from train import final_dr

EPISODES = 20
STEPS = 2000  # 10 s at 200 Hz
BASE_SEED = 1000
GAINS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MASSES = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
DELAYS = [0, 1, 2, 3]
PUSH_STEP = 400          # t = 2 s
PUSH_DURATION = 10       # steps (50 ms)
PUSH_IMPULSES = [round(0.0025 * i, 4) for i in range(1, 17)]  # N*s, 0.0025 .. 0.04


def make_env(dr):
    # A fresh env per condition: the parent skips randomization for (1.0, 1.0) ranges, so a reused
    # model would keep the previous condition's mass or gain.
    return BalanceBotEnv(mjcf_path=common.MJCF_PATH, domain_rand=dr)


def episode(env, actor, seed, push_impulse=0.0):
    obs, _ = env.reset(seed=seed)
    sign = 1.0 if seed % 2 == 0 else -1.0
    pitch_sum = action_sum = 0.0
    fell = False
    for step in range(STEPS):
        action = actor(obs)
        pushing = push_impulse and PUSH_STEP <= step < PUSH_STEP + PUSH_DURATION
        if pushing:
            # Same effect as xfrc_applied on the chassis, which the parent step() clears.
            heading = env.data.xmat[env._chassis_id].reshape(3, 3)[:, 0].copy()
            heading[2] = 0.0
            heading /= np.linalg.norm(heading)
            force = sign * heading * push_impulse / (PUSH_DURATION * env.model.opt.timestep)
            mujoco.mj_applyFT(env.model, env.data, force, np.zeros(3),
                              env.data.xipos[env._chassis_id], env._chassis_id,
                              env.data.qfrc_applied)
        obs, _, terminated, _, _ = env.step(action.copy())
        if pushing:
            env.data.qfrc_applied[:] = 0.0
        pitch_sum += abs(env._pitch)  # noise-free filtered pitch
        action_sum += float(np.abs(action).mean())
        if terminated:
            fell = True
            break
    n = step + 1
    return {"fell": fell, "pitch": pitch_sum / n, "action": action_sum / n,
            "drift": float(np.hypot(env.data.qpos[0], env.data.qpos[1]))}


def condition(actor, dr, push_impulse=0.0):
    env = make_env(dr)
    runs = [episode(env, actor, BASE_SEED + i, push_impulse) for i in range(EPISODES)]
    env.close()
    return {"fall_rate": float(np.mean([r["fell"] for r in runs])),
            **{k: float(np.mean([r[k] for r in runs])) for k in ("pitch", "drift", "action")}}


def evaluate_policy(job):
    name, path = job
    torch.set_num_threads(1)
    load = actor_from_header if str(path).endswith(".h") else actor_from_checkpoint
    actor = NumpyActor(load(path))

    grid = []
    for gain in GAINS:
        row = []
        for mass in MASSES:
            dr = final_dr()
            dr.motor_gain_range = (gain, gain)
            dr.mass_scale_range = (mass, mass)
            row.append(condition(actor, dr))
        grid.append(row)

    delay = []
    for steps in DELAYS:
        dr = final_dr()
        dr.action_delay_steps, dr.action_delay_random = steps, False
        delay.append(condition(actor, dr))

    # Push test: random pushes off, so the single impulse is the only external push.
    survival = []
    for impulse in PUSH_IMPULSES:
        dr = final_dr()
        dr.push_prob = 0.0
        survival.append(1.0 - condition(actor, dr, impulse)["fall_rate"])
    largest = 0.0
    for impulse, rate in zip(PUSH_IMPULSES, survival):
        if rate < 0.9:
            break
        largest = impulse

    print("evaluated", name, flush=True)
    return name, {"grid": grid, "delay": delay, "push_survival": survival, "push_max": largest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--deployed", type=Path, help="actor.h or checkpoint of the robot's policy")
    args = parser.parse_args()

    policies = [(p.parent.name, p) for p in sorted((common.HERE / "runs").glob("*_s*/best_model.cleanrl_model"))
                if (p.parent / "DONE").exists()]
    if args.deployed:
        policies.append(("deployed", args.deployed.resolve()))
    assert policies, "no finished runs found"

    with ProcessPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(evaluate_policy, policies))

    out = common.HERE / "results"
    out.mkdir(exist_ok=True)
    meta = {"episodes": EPISODES, "steps": STEPS, "base_seed": BASE_SEED, "gains": GAINS,
            "masses": MASSES, "delays": DELAYS, "push_impulses": PUSH_IMPULSES}
    (out / "eval.json").write_text(json.dumps({"meta": meta, "policies": results}, indent=1))


if __name__ == "__main__":
    main()
