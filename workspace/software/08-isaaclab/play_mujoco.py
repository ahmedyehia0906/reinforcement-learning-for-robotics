# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Render one robot in the MuJoCo env with an actor.h, same conditions as play_isaac.py --phase 1 --kick K --push-at T
(no noise, no randomization), for the sim-to-sim side-by-side clip. Run with the MuJoCo Python."""
import argparse
import sys
from pathlib import Path

import imageio
import imageio_ffmpeg  # noqa: F401  (registers the ffmpeg writer)
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "04-domain-randomization"))
from balance_bot_env_dr import BalanceBotEnv
from actor_np import HeaderActor

parser = argparse.ArgumentParser()
parser.add_argument("--actor", required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--label", default="MuJoCo")
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--kick", type=float, default=0.3)
parser.add_argument("--push-at", type=float, default=2.0)
parser.add_argument("--push-n", type=float, default=0.3)
parser.add_argument("--size", type=int, nargs=2, default=[960, 720])
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--azimuth", type=float, default=90.0)
args = parser.parse_args()

mjcf = HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"
env = BalanceBotEnv(mjcf_path=mjcf, domain_rand=None)
env.reset(seed=0)
d, m = env.data, env.model
d.qvel[4] = args.kick
mujoco.mj_forward(m, d)
env._pitch = 0.0
obs = env._get_obs()
actor = HeaderActor(args.actor)
w, h = args.size
m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
renderer = mujoco.Renderer(m, height=h, width=w)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.0, 0.0, 0.04]
cam.distance, cam.azimuth, cam.elevation = 0.45, args.azimuth, -8
try:
    font = ImageFont.truetype("arial.ttf", 34)
except OSError:
    font = ImageFont.load_default()
writer = imageio.get_writer(str(args.out), fps=args.fps, codec="libx264", quality=None,
                            ffmpeg_params=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"])
every = round(200 / args.fps)
for i in range(int(args.seconds * 200)):
    a = np.clip(actor(obs), -1, 1)
    d.xfrc_applied[env._chassis_id, :] = 0.0
    if i == int(args.push_at * 200):
        d.xfrc_applied[env._chassis_id, 0] = args.push_n
    d.ctrl[env.left_motor_id], d.ctrl[env.right_motor_id] = a
    mujoco.mj_step(m, d)
    obs = env._get_obs()
    if i % every == 0:
        pass   # static camera, same as the Isaac Lab clip
        renderer.update_scene(d, cam)
        img = Image.fromarray(renderer.render())
        ImageDraw.Draw(img).text((15, 12), f"{args.label}    t = {i / 200:4.1f} s", fill=(0, 0, 0), font=font)
        writer.append_data(np.asarray(img))
writer.close()
print("WROTE", args.out)
