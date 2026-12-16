# SPDX-License-Identifier: Apache-2.0
"""Print the Isaac Lab BALA2 asset's masses, inertias, centres of mass, joint axes and wheel radius next to the MJCF's."""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch
import json
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from bala2_asset import BALA2_CFG, URDF

from pathlib import Path
ref = json.loads((Path(__file__).resolve().parent / "assets/mjcf_reference.json").read_text())
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
robot = Articulation(BALA2_CFG.replace(prim_path="/World/Robot"))
sim.reset()
robot.update(0.005)
v = robot.root_physx_view
print("bodies", robot.body_names, "joints", robot.joint_names)
rows = []
iw_names = {"chassis": "chassis", "wheel_left": "wheel_left", "wheel_right": "wheel_right"}
mass = v.get_masses()[0].numpy(); inert = v.get_inertias()[0].numpy().reshape(-1, 3, 3); com = v.get_coms()[0].numpy()
for i, name in enumerate(robot.body_names):
    b = ref["bodies"][name]
    rows.append((name, "mass", round(float(mass[i]), 6), b["mass"]))
    rows.append((name, "inertia diag", np.diag(inert[i]).round(9).tolist(), b["inertia"]))
    rows.append((name, "com (body frame)", com[i][:3].round(5).tolist(), b["com"]))
print("| body | quantity | Isaac Lab | MJCF |\n|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
pos = robot.data.body_pos_w[0].cpu().numpy()
print("body positions (world, reset):", dict(zip(robot.body_names, pos.round(4).tolist())))
print("wheel offsets MJCF:", ref["bodies"]["wheel_left"]["pos_in_parent"], ref["bodies"]["wheel_right"]["pos_in_parent"])
print("joint axes MJCF:", [ref["joints"][n]["axis"] for n in robot.joint_names])
print("armature/friction:", v.get_dof_armatures()[0].tolist(), v.get_dof_friction_coefficients()[0].tolist())
try:
    print("viscous:", v.get_dof_viscous_frictions()[0].tolist())
except Exception as e:
    print("viscous n/a", e)
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
