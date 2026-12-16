# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Run the existing MuJoCo robustness evaluation (07-privileged-critic/eval_robustness.py, unchanged: same grid, delay sweep,
push test, evaluation seeds) on actor.h files, e.g. the Isaac Lab-trained ones. Run with the MuJoCo Python.

    python eval_mujoco_isaac.py --jobs 6 --out results/mujoco_eval_isaac.json name1=runs/isaac/x/actor.h name2=...
    add --friction-fixed to evaluate in the friction-fixed MuJoCo env (balance_bot_env_friction_fix.py)
    add --grid-only to skip the delay and push tests
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
P07 = HERE.parent / "07-privileged-critic"
sys.path.insert(0, str(P07))

import eval_robustness as er  # noqa: E402  (unchanged upstream-of-this-task module)


def job(item):
    (name, path), friction_fixed, grid_only, no_joint_friction, stress = item
    if stress:   # harder conditions with the same code: lower motor gains, longer delays, bigger pushes
        er.GAINS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
        er.DELAYS = [3, 4, 5, 6, 8]
        er.PUSH_IMPULSES = [round(0.04 + 0.02 * i, 3) for i in range(9)]
    if friction_fixed or no_joint_friction:
        from balance_bot_env_friction_fix import FrictionFixedBalanceBotEnv
        import common

        def make_env(dr):
            env = (FrictionFixedBalanceBotEnv if friction_fixed else er.BalanceBotEnv)(mjcf_path=common.MJCF_PATH, domain_rand=dr)
            if no_joint_friction:
                env.model.dof_frictionloss[:] = 0.0    # stress test: no dry friction in the wheel joints
            return env
        er.make_env = make_env
    if grid_only:
        er.DELAYS, er.PUSH_IMPULSES = [0], [0.0025]
    return er.evaluate_policy((name, path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("actors", nargs="+", help="name=path/to/actor.h")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--friction-fixed", action="store_true")
    parser.add_argument("--grid-only", action="store_true")
    parser.add_argument("--stress", action="store_true", help="extended stress: gains 0.2-0.6, delays 3-8 steps, pushes 0.04-0.2 N s (not the unchanged protocol)")
    parser.add_argument("--no-joint-friction", action="store_true", help="stress test: set the MJCF wheel-joint frictionloss to 0")
    args = parser.parse_args()
    policies = [tuple(a.split("=", 1)) for a in args.actors]
    policies = [(n, str(Path(p).resolve())) for n, p in policies]
    existing = {}
    if args.out.exists():
        existing = json.loads(args.out.read_text()).get("policies", {})
    todo = [p for p in policies if p[0] not in existing]
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, res in pool.map(job, [(p, args.friction_fixed, args.grid_only, args.no_joint_friction, args.stress) for p in todo]):
            existing[name] = res
            meta = {"episodes": er.EPISODES, "steps": er.STEPS, "base_seed": er.BASE_SEED,
                    "gains": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6] if args.stress else er.GAINS, "masses": er.MASSES,
                    "delays": [3, 4, 5, 6, 8] if args.stress else ([0] if args.grid_only else er.DELAYS),
                    "push_impulses": [round(0.04 + 0.02 * i, 3) for i in range(9)] if args.stress else ([0.0025] if args.grid_only else er.PUSH_IMPULSES), "stress": args.stress, "friction_fixed": args.friction_fixed, "no_joint_friction": args.no_joint_friction}
            args.out.write_text(json.dumps({"meta": meta, "policies": existing}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
