# SPDX-License-Identifier: Apache-2.0
"""Passive tilt test, Isaac Lab side (same protocol as plant_test_mujoco.py)."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--nofric", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.utils.math import quat_apply_inverse
from bala2_asset import BALA2_CFG, coulomb_torque

HERE = Path(__file__).resolve().parent
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
g = sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8, restitution=0.0))
g.func("/World/ground", g)
robot = Articulation(BALA2_CFG.replace(prim_path="/World/Robot"))
sim.reset()
out = {}
for name, th, tau in (("tilt15", 0.15, 0.0), ("tilt03", 0.03, 0.0), ("torque_ground", 0.0, 0.0015), ("roll5", 0.0, 0.0), ("rest", 0.0, 0.0)):
    root = torch.zeros(1, 13, device="cuda:0"); root[:, 2] = 0.0225
    root[:, 3] = float(np.cos(th / 2)); root[:, 5] = float(np.sin(th / 2))
    robot.write_root_pose_to_sim(root[:, :7]); robot.write_root_link_velocity_to_sim(root[:, 7:])
    z = torch.zeros(1, 2, device="cuda:0")
    jv0 = torch.full((1, 2), 5.0 if name == "roll5" else 0.0, device="cuda:0")
    robot.write_joint_state_to_sim(z, jv0)
    sim.step(render=False)   # settle bookkeeping (state is rewritten below)
    robot.write_root_pose_to_sim(root[:, :7]); robot.write_root_link_velocity_to_sim(root[:, 7:]); robot.write_joint_state_to_sim(z, jv0)
    rec = []
    for i in range(200):
        t = torch.full((1, 2), tau, device="cuda:0")
        robot.set_joint_effort_target(t + (0.0 if args.nofric else 1.0) * coulomb_torque(robot.data.joint_vel[:, :2], t, 0.005))
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(0.005)
        q = robot.data.root_link_quat_w
        up_b = quat_apply_inverse(q, torch.tensor([[0.0, 0.0, 1.0]], device="cuda:0"))
        rec.append([(-torch.atan2(up_b[:, 0], up_b[:, 2])).item(), robot.data.root_link_pos_w[0, 0].item(), robot.data.root_link_pos_w[0, 2].item(),
                    robot.data.joint_vel[0, 0].item(), robot.data.root_link_ang_vel_b[0, 1].item(), robot.data.root_link_lin_vel_w[0, 0].item()])
    out[name] = np.array(rec)
np.savez(HERE / ("results/plant_isaac_nofric" + __import__("os").environ.get("BALA2_JFRIC", "") + ".npz" if args.nofric else "results/plant_isaac.npz"), **out)
for k, v in out.items():
    print("RES", k, "pitch@0,10,50,100,199", v[[0, 9, 49, 99, 199], 0].round(4), "x", v[[9, 49, 99, 199], 1].round(4), "vx@1,10,50", v[[1,9,49],5].round(3))
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
