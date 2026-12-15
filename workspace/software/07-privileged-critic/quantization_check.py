# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Analysis only: why is privileged_s44 shakier on the robot than baseline_v2_s43? (See
results/hardware/predictions_quantization.md.) Writes results/hardware/quantization_check.json.

    python quantization_check.py     # venv-train (needs torch and mujoco)
"""
import csv
import json

import numpy as np
import torch

import common
import eval_robustness as er
from policy import NumpyActor, actor_from_header
from train import final_dr
from balance_bot_env_priv import BalanceBotEnv

HW = common.HERE / "results" / "hardware"
SOFT = common.HERE.parent
ACTORS = {
    "deployed": SOFT / "04-domain-randomization/balance_bot_fixes/actor.h",
    "baseline_v2_s43": common.HERE / "runs/v2/baseline_v2_s43/actor.h",
    "privileged_s44": common.HERE / "firmware/balance_bot_fixes_privileged/actor.h",
}
LOGS = ["baseline_v2_s43", "privileged_s44"]
TICK = 2.0 * np.pi / 420.0 / 0.005   # 2.992 rad/s
INPUTS = ["pitch", "pitch_rate", "wheel_vel_left", "wheel_vel_right"]
DEADBAND = 0.0053


def load_log(name):
    rows = [r for r in csv.reader(l for l in open(HW / f"{name}.csv") if not l.startswith("#"))]
    d = {k: np.array([float(r[i]) for r in rows[1:]]) for i, k in enumerate(rows[0])}
    return d


def running_segments(d):
    """Index arrays of consecutive logged samples with state == 1 (motors running, no tip)."""
    run = d["state"] == 1
    idx = np.flatnonzero(np.diff(np.r_[0, run.astype(int), 0]))
    return [np.arange(a, b) for a, b in zip(idx[::2], idx[1::2])]


def obs_of(d, wheel=None):
    w = (d["wheel_vel_left"], d["wheel_vel_right"]) if wheel is None else wheel
    return np.stack([d["pitch"] + d["pitch_off"], d["pitch_rate"], w[0], w[1]], axis=1).astype(np.float32)


def act(torch_actor, obs):
    with torch.no_grad():
        return np.clip(torch_actor(torch.from_numpy(obs)).numpy(), -1, 1)


def trailing_mean(x, k):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def action_change(actions, segs):
    """Mean |action change| per logged sample, both motors, within running segments only."""
    diffs = np.concatenate([np.abs(np.diff(actions[s], axis=0)).mean(axis=1) for s in segs if len(s) > 1])
    return float(diffs.mean())


def jump_share(actions, d, segs):
    tot = jump = n = nj = 0.0
    for s in segs:
        da = np.abs(np.diff(actions[s], axis=0)).mean(axis=1)
        dv = np.maximum(np.abs(np.diff(d["wheel_vel_left"][s])), np.abs(np.diff(d["wheel_vel_right"][s])))
        j = dv >= TICK - 0.05
        tot += da.sum(); jump += da[j].sum(); n += len(da); nj += j.sum()
    return {"share_of_change": float(jump / tot), "share_of_steps": float(nj / n)}


def main():
    torch.set_num_threads(1)
    actors = {n: actor_from_header(p) for n, p in ACTORS.items()}
    logs = {n: load_log(n) for n in LOGS}
    segs = {n: running_segments(logs[n]) for n in LOGS}
    out = {"tick": float(TICK)}

    # ---- 1. Jacobians at hardware operating points
    jac = {}
    for pn, actor in actors.items():
        per_log, pooled = {}, []
        for ln in LOGS:
            pts = np.concatenate([obs_of(logs[ln])[s] for s in segs[ln]])
            x = torch.from_numpy(pts).requires_grad_(True)
            # Batch elements are independent, so J[o, b, i] of the batch-summed output is the per-sample Jacobian.
            J = torch.autograd.functional.jacobian(lambda z: actor(z).sum(0), x)   # (2, n, 4)
            Jn = np.stack([J[o, np.arange(len(pts)), :].numpy() for o in range(2)])   # (2, n, 4)
            per_log[ln] = np.abs(Jn)
            pooled.append(np.abs(Jn))
        allJ = np.concatenate(pooled, axis=1)
        jac[pn] = {
            "pooled_median": np.median(allJ, axis=(0, 1)).tolist(),
            "per_log_median": {ln: np.median(per_log[ln], axis=(0, 1)).tolist() for ln in LOGS},
            "pooled_median_left": np.median(allJ[0], axis=0).tolist(),
            "pooled_median_right": np.median(allJ[1], axis=0).tolist(),
        }
        # effect of one tick on both wheels' velocity, and share of action std explained per input
        jac[pn]["one_tick_effect"] = [float(np.median(allJ[:, :, 2]) * TICK), float(np.median(allJ[:, :, 3]) * TICK)]
    out["jacobian"] = jac
    stds = np.concatenate([obs_of(logs[ln])[s] for ln in LOGS for s in segs[ln]]).std(axis=0)
    out["input_std_hw"] = stds.tolist()
    out["jacobian_times_std"] = {pn: (np.array(j["pooled_median"]) * stds).tolist() for pn, j in jac.items()}

    # ---- 2. Replay and 3. counterfactual smoothing
    replay = {}
    variants = {"raw": None, "ma4": 4, "ma8": 8, "zero_wheels": 0}
    for ln in LOGS:
        d = logs[ln]
        for pn, actor in actors.items():
            res = {}
            for vn, k in variants.items():
                if k is None:
                    w = None
                elif k == 0:
                    w = (np.zeros_like(d["t_ms"]), np.zeros_like(d["t_ms"]))
                else:   # causal moving average, restarted at each running segment so a tip does not leak in
                    w = [np.array(d[c], dtype=float) for c in ("wheel_vel_left", "wheel_vel_right")]
                    for s in segs[ln]:
                        for i, c in enumerate(("wheel_vel_left", "wheel_vel_right")):
                            w[i][s] = trailing_mean(d[c][s], k)
                a = act(actor, obs_of(d, w))
                res[vn] = {"mean_abs_change": action_change(a, segs[ln])}
                if vn == "raw":
                    res[vn]["jump"] = jump_share(a, d, segs[ln])
                    if pn == ln:   # validation against the logged action (deadband applied)
                        a_db = np.where(np.abs(a) < DEADBAND, 0.0, a)
                        idx = np.concatenate(segs[ln])
                        err = np.abs(a_db[idx] - np.stack([d["action_left"], d["action_right"]], 1)[idx])
                        res[vn]["replay_error_mean"] = float(err.mean())
                        res[vn]["replay_error_max"] = float(err.max())
            replay[f"{ln}|{pn}"] = res
        # logged closed-loop value for reference
        a_log = np.stack([d["action_left"], d["action_right"]], 1)
        out.setdefault("logged_closed_loop", {})[ln] = {"mean_abs_change": action_change(a_log, segs[ln]),
                                                         "jump": jump_share(a_log, d, segs[ln])}
    out["replay"] = replay

    # ---- 4. Sim vs real wheel-velocity inputs
    def stats(v):
        v = np.asarray(v)
        return {"n": int(len(v)), "exact_zero": float((v == 0).mean()), "within_0.1": float((np.abs(v) < 0.1).mean()),
                "within_half_tick": float((np.abs(v) < TICK / 2).mean()), "std": float(v.std()),
                "mean_abs": float(np.abs(v).mean()), "p95_abs": float(np.percentile(np.abs(v), 95)),
                "p99_abs": float(np.percentile(np.abs(v), 99)), "max_abs": float(np.abs(v).max()),
                "distinct": int(len(np.unique(np.round(v, 3))))}
    out["hw_wheel"] = {ln: stats(np.concatenate([np.r_[logs[ln]["wheel_vel_left"][s], logs[ln]["wheel_vel_right"][s]]
                                                  for s in segs[ln]])) for ln in LOGS}
    sim = {}
    for pn, actor in actors.items():
        npa = NumpyActor(actor)
        dr = final_dr()
        dr.motor_gain_range = (1.0, 1.0)
        dr.mass_scale_range = (1.0, 1.0)
        env = er.make_env(dr)
        wheel, changes, falls = [], [], 0
        for ep in range(20):
            obs, _ = env.reset(seed=er.BASE_SEED + ep)
            prev = None
            acts = []
            for step in range(er.STEPS):          # 10 s at 200 Hz
                a = npa(obs)
                wheel += [obs[2], obs[3]]
                acts.append(a)
                obs, _, term, _, _ = env.step(a.copy())
                if term:
                    falls += 1
                    break
            acts = np.array(acts)
            if len(acts) > 3:
                changes.append(np.abs(np.diff(acts[::2], axis=0)).mean())   # 10 ms stride, as in the logs
        env.close()
        sim[pn] = {"wheel": stats(wheel), "mean_abs_change_10ms": float(np.mean(changes)), "falls_of_20": falls}
    out["sim"] = sim

    (HW / "quantization_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("jacobian_times_std",)}, indent=1))


if __name__ == "__main__":
    main()
