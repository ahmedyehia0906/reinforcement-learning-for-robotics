# SPDX-License-Identifier: Apache-2.0
"""Scale shot, sim-to-sim side-by-side (Isaac Lab and MuJoCo, one robot, same push) and baseline-vs-privileged clip."""
import os
import subprocess
import sys
from pathlib import Path

from make_videos import FFMPEG, HERE, render

V = "results/videos"
BASE = "runs/isaac/e2_baseline_s1"
PRIV = "runs/isaac/e2_privileged_s1"

# 1. scale shot: 1024 robots (32 x 32), final policy, camera pulling back slowly
render("vid_scale", f"{BASE}/phase7_actor.pt", "1024_robots_final_policy_pushes_on", f"{V}/scale.mp4", envs=1024, spacing=0.6, seconds=12,
       extra=("--cam-height", "5.0", "--pullback"))
# 2. sim-to-sim: one robot in Isaac Lab, same actor in MuJoCo (rendered with the MuJoCo Python), same kick and push
render("vid_s2s_isaac", f"{BASE}/phase7_actor.pt", "Isaac_Lab", f"{V}/s2s_isaac.mp4", envs=1, spacing=2.0, seconds=8,
       extra=("--phase", "1", "--kick", "0.3", "--push-at", "2.0", "--push-n", "0.3", "--side", "--cam-height", "0.10", "--cam-back", "0.45",
              "--resolution", "960", "720", "--no-caption-standing"))
mj = HERE / V / "s2s_mujoco.mp4"
if not mj.exists():
    subprocess.run([os.environ.get("MUJOCO_PYTHON", sys.executable), "play_mujoco.py", "--actor", f"{BASE}/actor.h", "--out", f"{V}/s2s_mujoco.mp4",
                    "--label", "MuJoCo", "--seconds", "8"], cwd=str(HERE), env={**__import__("os").environ, "MUJOCO_GL": "glfw", "PYTHONUTF8": "1"}, check=True)
out = HERE / V / "sim_to_sim_side_by_side.mp4"
subprocess.run([FFMPEG, "-y", "-i", str(HERE / V / "s2s_isaac.mp4"), "-i", str(mj), "-filter_complex", "[0:v][1:v]hstack=inputs=2", "-c:v", "libx264",
                "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
# 3. baseline vs privileged, same seed and conditions, close view of 36 robots each
for tag, run in (("baseline", BASE), ("privileged", PRIV)):
    render(f"vid_cmp_{tag}", f"{run}/phase7_actor.pt", f"{tag}_critic_same_seed", f"{V}/cmp_{tag}.mp4", envs=36, spacing=0.5, seconds=10,
           extra=("--cam-height", "1.9", "--seed", "11"))
subprocess.run([FFMPEG, "-y", "-i", str(HERE / V / "cmp_baseline.mp4"), "-i", str(HERE / V / "cmp_privileged.mp4"), "-filter_complex",
                "[0:v]scale=960:-2[a];[1:v]scale=960:-2[b];[a][b]hstack=inputs=2", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                str(HERE / V / "baseline_vs_privileged.mp4")], check=True)
print("extra videos written")
