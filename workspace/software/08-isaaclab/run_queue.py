# SPDX-License-Identifier: Apache-2.0
"""Run a list of train_isaac.py jobs, at most --max-active at a time (Isaac processes need ~4.5 GB RAM each), through the
machine's start_job.ps1. Safe to re-run: finished runs (a DONE file) are skipped.

    python run_queue.py --name-prefix e2 --variants baseline privileged --seeds 0 1 2 3 4 5 6 7 8 9 --num-envs 16384 \
        --steps-per-phase 4e6 --max-active 3
"""
import argparse
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RL = HERE.parents[3]   # folder holding start_job.ps1 and env_isaaclab
parser = argparse.ArgumentParser()
parser.add_argument("--name-prefix", required=True)
parser.add_argument("--variants", nargs="+", default=["baseline", "privileged"])
parser.add_argument("--seeds", nargs="+", type=int, required=True)
parser.add_argument("--num-envs", type=int, required=True)
parser.add_argument("--horizon", type=int, default=24)
parser.add_argument("--mb-size", type=int, default=6144)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--steps-per-phase", default="4e6")
parser.add_argument("--snapshots-per-phase", type=int, default=4)
parser.add_argument("--max-active", type=int, default=3)
parser.add_argument("--config", nargs=2, action="append", metavar=("NAME", "ARGS"),
                    help='named configuration with extra train_isaac.py arguments, e.g. --config enc4 "--enc-window 4"; '
                         "jobs are then named <prefix>_<config>_<variant>_s<seed>")
args = parser.parse_args()

configs = args.config or [("", "")]
jobs = [(f"{args.name_prefix}_{c + '_' if c else ''}{v}_s{s}", v, s, extra) for s in args.seeds for c, extra in configs for v in args.variants]
active = {}   # name -> (start time, log dir)
pending = [j for j in jobs if not (HERE / "runs/isaac" / j[0] / "DONE").exists()]
failed = []


def launch(name, variant, seed, extra=""):
    out = f"runs/isaac/{name}"
    script_args = ",".join(f"'{a}'" for a in [
        "--variant", variant, "--seed", str(seed), "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
        "--mb-size", str(args.mb_size), "--epochs", str(args.epochs), "--steps-per-phase", str(args.steps_per_phase),
        "--snapshots-per-phase", str(args.snapshots_per_phase), "--out", out] + extra.split() + ["--kit_args=--/app/vulkan=false"])
    cmd = (f".\\start_job.ps1 -Name {name} -Script train_isaac.py -WorkDir 'reinforcement-learning-for-robotics\\workspace\\software\\08-isaaclab' "
           f"-ScriptArgs {script_args}")
    tmp = HERE / "runs" / f"launch_{name}.txt"
    tmp.parent.mkdir(exist_ok=True)
    for attempt in range(3):   # PowerShell occasionally returns without output; try again
        with open(tmp, "w") as f:   # a file, not a pipe: the job inherits no pipe and the call returns at once
            subprocess.run(["powershell", "-NoProfile", "-Command", cmd], cwd=str(RL), stdout=f, stderr=subprocess.STDOUT)
        found = [l for l in tmp.read_text(errors="replace").splitlines() if "\\jobs\\" in l]
        if found:
            break
        print(time.strftime("%H:%M:%S"), "launch of", name, "gave no job folder, retrying", flush=True)
        time.sleep(60)
    log_dir = found[-1].strip()
    print(time.strftime("%H:%M:%S"), "started", name, flush=True)
    active[name] = (time.time(), Path(log_dir))


while pending or active:
    for name in list(active):
        t0, log = active[name]
        done = (HERE / "runs/isaac" / name / "DONE").exists()
        err = log / "err.log"
        text = err.read_text(errors="replace") if err.exists() else ""
        crashed = "Windows fatal exception" in text[:20000] or "Traceback (most recent call last)" in text
        stale = (log / "out.log").exists() and time.time() - (log / "out.log").stat().st_mtime > 900
        if done:
            print(time.strftime("%H:%M:%S"), "finished", name, f"{time.time() - t0:.0f}s", flush=True)
            del active[name]
        elif crashed or stale:
            print(time.strftime("%H:%M:%S"), "FAILED", name, "crashed" if crashed else "stale", flush=True)
            pid = int((log / "pid.txt").read_text())
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            failed.append(name)
            del active[name]
    while pending and len(active) < args.max_active:
        launch(*pending.pop(0))
    time.sleep(15)
print("QUEUE DONE; failed:", failed, flush=True)
