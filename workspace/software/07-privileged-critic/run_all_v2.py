# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Queue the fixed-trainer runs:  python run_all_v2.py --jobs 6 [--seeds 45 46]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

import common


def run(job):
    variant, seed = job
    out = common.HERE / "runs" / "v2" / f"{variant}_v2_s{seed}"
    if (out / "DONE").exists():
        return f"{out.name}: already done"
    assert not out.exists(), f"{out} holds an unfinished run; move it aside first"
    out.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
    with open(out / "train.log", "w") as log:
        code = subprocess.run(
            [sys.executable, "-u", str(common.HERE / "train_v2.py"), "--variant", variant,
             "--seed", str(seed), "--out", str(out)],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        ).returncode
    return f"{out.name}: exit {code}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    jobs = [(v, s) for s in args.seeds for v in ("baseline", "privileged")]
    with ThreadPoolExecutor(args.jobs) as pool:
        for message in pool.map(run, jobs):
            print(message, flush=True)
