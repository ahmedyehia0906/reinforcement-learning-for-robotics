# SPDX-License-Identifier: Apache-2.0
"""Free-fall joint tests, Isaac Lab side (same protocol as joint_tests_mujoco.py)."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from bala2_asset import BALA2_CFG, coulomb_torque

HERE = Path(__file__).resolve().parent
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
robot = Articulation(BALA2_CFG.replace(prim_path="/World/Robot"))
sim.reset()
out = {}
for name, v0, ctrl in (("spindown", 20.0, 0.0), ("torque_step", 0.0, 1.0), ("small_torque", 0.0, 0.03), ("spin_slow", 3.0, 0.0)):
    root = torch.zeros(1, 13, device="cuda:0"); root[:, 2] = 1.0; root[:, 3] = 1.0
    robot.write_root_pose_to_sim(root[:, :7]); robot.write_root_link_velocity_to_sim(root[:, 7:])
    jp = torch.zeros(1, 2, device="cuda:0"); jv = torch.tensor([[v0, 0.0]], device="cuda:0")
    robot.write_joint_state_to_sim(jp, jv)
    wl, wr, wy = [], [], []
    for i in range(100):
        tau = torch.tensor([[0.05 * ctrl, 0.0]], device="cuda:0")
        robot.set_joint_effort_target(tau + coulomb_torque(robot.data.joint_vel[:, :2], tau, 0.005))
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(0.005)
        wl.append(robot.data.joint_vel[0, 0].item()); wr.append(robot.data.joint_vel[0, 1].item()); wy.append(robot.data.root_link_ang_vel_b[0, 1].item())
    out[name + "/wl"] = np.array(wl); out[name + "/wr"] = np.array(wr); out[name + "/chassis_wy"] = np.array(wy)
np.savez(HERE / "results/joint_tests_isaac.npz", **out)
for k in ("spindown", "torque_step", "small_torque", "spin_slow"):
    print("RES", k, "wl at 10/50/100:", out[k + "/wl"][[9, 49, 99]].round(3), "chassis wy 100:", out[k + "/chassis_wy"][99].round(4))
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
