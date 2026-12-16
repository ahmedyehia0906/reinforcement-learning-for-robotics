# SPDX-License-Identifier: Apache-2.0
"""
Render the progress montage, the scale shot and the baseline-vs-privileged clip with play_isaac.py (one Isaac process at a
time) and join them with ffmpeg (H.264, -preset veryfast).

    python make_videos.py --run runs/isaac/e2_baseline_s1 --other runs/isaac/e2_privileged_s1 --out results/videos
Run with any Python; it calls start_job.ps1 for the Isaac processes and waits for each clip.
"""
import argparse
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
RL = HERE.parents[3]
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def render(name, actor, label, out, envs=256, spacing=0.5, seconds=12, extra=("--cam-height", "4.6")):
    out_path = HERE / out
    if out_path.exists():
        return
    args = ["--actor", actor, "--label", label.replace(" ", "_"), "--out", out, "--num-envs", str(envs), "--spacing", str(spacing),
            "--seconds", str(seconds), *extra, "--kit_args=--/app/vulkan=false"]
    cmd = (f".\\start_job.ps1 -Name {name} -Script play_isaac.py -WorkDir 'reinforcement-learning-for-robotics\\workspace\\software\\08-isaaclab' "
           f"-ScriptArgs {','.join(repr(a) for a in args)}")
    tmp = HERE / "runs" / f"launch_{name}.txt"
    with open(tmp, "w") as f:
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd], cwd=str(RL), stdout=f, stderr=subprocess.STDOUT)
    log = sorted((RL / "jobs").glob(f"{name}_*"))[-1] / "out.log"
    t0 = time.time()
    while True:
        text = log.read_text(errors="replace") if log.exists() else ""
        if "WROTE" in text:
            break
        err = log.parent / "err.log"
        if err.exists() and "Traceback (most recent call last)" in err.read_text(errors="replace"):
            raise RuntimeError(f"rendering {out} failed, see {err}")
        if time.time() - t0 > 1200:
            raise RuntimeError(f"timeout rendering {out}")
        time.sleep(5)
    time.sleep(3)


def caption_frames(text):
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run dir with phase{p}_actor.pt (the policy shown in the montage)")
    parser.add_argument("--other", help="a run of the other variant, for the side-by-side clip")
    parser.add_argument("--out", default="results/videos")
    parser.add_argument("--iters-per-phase", type=int, default=6)
    args = parser.parse_args()
    run, vids = args.run, args.out
    ipp = args.iters_per_phase
    clips = [("random_init", "random", "iteration_0_random_policy", f"{vids}/c0.mp4"),
             ("end_p1", f"{run}/phase1_actor.pt", f"iteration_{1 * ipp}_end_of_phase_1", f"{vids}/c1.mp4"),
             ("end_p4", f"{run}/phase4_actor.pt", f"iteration_{4 * ipp}_end_of_phase_4", f"{vids}/c2.mp4"),
             ("final", f"{run}/phase7_actor.pt", f"iteration_{7 * ipp}_final_phase_7", f"{vids}/c3.mp4")]
    for name, actor, label, out in clips:
        render("vid_" + name, actor, label, out)
    listing = HERE / vids / "concat.txt"
    listing.write_text("".join(f"file '{Path(c[3]).name}'\n" for c in clips))
    subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", str(HERE / vids / "progress_montage.mp4")], check=True)
    print("montage written")
