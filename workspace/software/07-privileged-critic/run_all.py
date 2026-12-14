# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Queue the remaining training runs, a few in parallel:  python run_all.py --jobs 6"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

import common


def run(job):
    variant, seed = job
    out = common.HERE / "runs" / f"{variant}_s{seed}"
    if (out / "DONE").exists():
        return f"{out.name}: already done"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")  # CPU, as in Dockerfile.cpu
    with open(out / "train.log", "w") as log:
        code = subprocess.run(
            [sys.executable, "-u", str(common.HERE / "train.py"), "--variant", variant,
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
