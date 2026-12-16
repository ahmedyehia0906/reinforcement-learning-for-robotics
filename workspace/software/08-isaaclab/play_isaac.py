# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Render a clip of many BALA2 robots in one Isaac Lab scene from a saved actor (.pt from train_isaac.py), with a caption
burned in (label, fraction still standing). Separate from training so training speed is not affected. Pushes (phase-7
randomization) are on; robots that tip over stay down so the fraction standing is visible.

    python play_isaac.py --actor runs/isaac/x/phase7_actor.pt --label "final" --out results/videos/clip.mp4 \
        --num-envs 256 --spacing 0.5 --seconds 12 --kit_args=--/app/vulkan=false

--actor random renders a randomly initialised actor (iteration 0).
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--actor", required=True)
parser.add_argument("--label", default="")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--spacing", type=float, default=0.5)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--phase", type=int, default=7)
parser.add_argument("--resolution", type=int, nargs=2, default=[1920, 1080])
parser.add_argument("--cam-height", type=float, default=0.0, help="0 = automatic")
parser.add_argument("--pullback", action="store_true", help="slowly move the camera back during the clip")
parser.add_argument("--side", action="store_true", help="camera on the -y side looking along +y (x motion horizontal)")
parser.add_argument("--cam-back", type=float, default=0.0, help="0 = automatic")
parser.add_argument("--kick", type=float, default=None, help="fixed initial pitch rate (rad/s)")
parser.add_argument("--push-at", type=float, default=None, help="time (s) of one horizontal push on every robot")
parser.add_argument("--push-n", type=float, default=0.3, help="push force (N, one step)")
parser.add_argument("--no-caption-standing", action="store_true")
parser.add_argument("--seed", type=int, default=7)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import imageio
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from isaaclab.utils.math import quat_apply_inverse
from bala2_env import Bala2Env, Bala2EnvCfg

cfg = Bala2EnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.scene.env_spacing = args.spacing
cfg.start_phase = args.phase
cfg.privileged = False
cfg.seed = args.seed
cfg.viewer.resolution = tuple(args.resolution)
env = Bala2Env(cfg, render_mode="rgb_array")
env.no_reset = True
if args.kick is not None:
    env.kick_override = args.kick
dev = env.device
torch.manual_seed(args.seed)

net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)).to(dev)
if args.actor == "random":
    from runner_setup import init_like_upstream  # same init as training starts from
    init_like_upstream(net, 0.01)
else:
    state = torch.load(args.actor, map_location=dev, weights_only=True)
    keys = sorted([k for k in state if k.startswith("mlp.") and k.endswith("weight")], key=lambda x: int(x.split(".")[1]))
    for dst, k in zip([net[0], net[2], net[4]], keys):
        dst.weight.data.copy_(state[k]); dst.bias.data.copy_(state[k.replace("weight", "bias")])

origins = env.scene.env_origins
centre = origins.mean(0).cpu().numpy()
extent = float((origins.max(0).values - origins.min(0).values).max())
height = args.cam_height or max(0.8, 0.75 * extent + 0.5)
back = args.cam_back or 0.5 * height


def set_camera(t):
    k = 1.0 + (1.2 * t if args.pullback else 0.0)
    eye = (centre[0], centre[1] - back * k, height * k) if args.side else (centre[0] - back * k, centre[1], height * k)
    env.sim.set_camera_view(eye=eye, target=(centre[0], centre[1], 0.0))


try:
    font = ImageFont.truetype("arial.ttf", 44)
except OSError:
    font = ImageFont.load_default()

obs, _ = env.reset()
args.out.parent.mkdir(parents=True, exist_ok=True)
writer = imageio.get_writer(str(args.out), fps=args.fps, codec="libx264", quality=None,
                            ffmpeg_params=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"])
steps = int(args.seconds * 200)
every = max(1, round(200 / args.fps))
for step in range(steps):
    with torch.no_grad():
        a = net(obs["policy"])
    if args.push_at is not None:
        env.push_override = torch.zeros(env.num_envs, 3, device=dev)
        if step == int(args.push_at * 200):
            env.push_override[:, 0] = args.push_n
    obs, _, _, _, _ = env.step(a)
    if step % every == 0:
        set_camera(step / steps)
        frame = env.render()
        if frame is None:
            continue
        frame = np.asarray(frame)[..., :3].copy()
        up = quat_apply_inverse(env.robot.data.root_link_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device=dev).repeat(env.num_envs, 1))
        standing = (torch.atan2(torch.hypot(up[:, 0], up[:, 1]), up[:, 2]) < np.radians(30)).float().mean().item()
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        text = f"{args.label}    t = {step / 200:4.1f} s" + ("" if args.no_caption_standing else f"    still standing: {100 * standing:3.0f}%")
        d.rectangle([20, 20, 20 + int(font.getlength(text)) + 30 if hasattr(font, "getlength") else 1200, 90], fill=(0, 0, 0))
        d.text((35, 28), text, fill=(255, 255, 255), font=font)
        writer.append_data(np.asarray(img))
writer.close()
print("WROTE", args.out, flush=True)
sys.stdout.flush()
os._exit(0)
