# SPDX-License-Identifier: Apache-2.0
"""Try several dry-friction models for the wheel joints in Isaac Lab against the MuJoCo plant tests (ground contact)."""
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
from isaaclab.utils.math import quat_apply_inverse
from bala2_asset import BALA2_CFG

HERE = Path(__file__).resolve().parent
MU, DT = 0.001, 0.005
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda:0"))
g = sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8, restitution=0.0))
g.func("/World/ground", g)
robot = Articulation(BALA2_CFG.replace(prim_path="/World/Robot"))
sim.reset()
mj = np.load(HERE / "results/plant_mujoco.npz")


def fric(kind, p, w, tau):
    if kind == "none":
        return torch.zeros_like(w)
    if kind == "stick":      # p = effective inertia
        return torch.clamp(-(p * w / DT + tau), -MU, MU)
    if kind == "visc":       # p = omega_eps
        return torch.clamp(-MU * w / p, -MU, MU)


def run(name, th, tau, kind, p):
    root = torch.zeros(1, 13, device="cuda:0"); root[:, 2] = 0.0225
    root[:, 3] = float(np.cos(th / 2)); root[:, 5] = float(np.sin(th / 2))
    z = torch.zeros(1, 2, device="cuda:0"); jv0 = torch.full((1, 2), 5.0 if name == "roll5" else 0.0, device="cuda:0")
    for _ in range(2):
        robot.write_root_pose_to_sim(root[:, :7]); robot.write_root_link_velocity_to_sim(root[:, 7:]); robot.write_joint_state_to_sim(z, jv0)
        sim.step(render=False)
    robot.write_root_pose_to_sim(root[:, :7]); robot.write_root_link_velocity_to_sim(root[:, 7:]); robot.write_joint_state_to_sim(z, jv0)
    rec = []
    for i in range(70):
        t = torch.full((1, 2), tau, device="cuda:0")
        robot.set_joint_effort_target(t + fric(kind, p, robot.data.joint_vel[:, :2], t))
        robot.write_data_to_sim(); sim.step(render=False); robot.update(DT)
        up_b = quat_apply_inverse(robot.data.root_link_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device="cuda:0"))
        rec.append([(-torch.atan2(up_b[:, 0], up_b[:, 2])).item(), robot.data.joint_vel[0, 0].item(), robot.data.root_link_ang_vel_b[0, 1].item()])
    return np.array(rec)


tests = (("tilt03", 0.03, 0.0), ("torque_ground", 0.0, 0.0015), ("roll5", 0.0, 0.0))
variants = [("none", 0)] + [("stick", s) for s in (4.9e-5, 2.5e-5, 1.2e-5, 5e-6)] + [("visc", e) for e in (0.1, 0.2, 0.4)]
for kind, p in variants:
    errs = []
    for name, th, tau in tests:
        r = run(name, th, tau, kind, p)
        m = mj[name][:70][:, [0, 3, 4]]
        errs.append(np.sqrt(((r - m) ** 2).mean(0)) / (np.abs(m).mean(0) + 1e-3))
    print("RES", kind, p, "rel-RMS(pitch, wv, wy) per test:", np.round(np.array(errs), 2).tolist(), "mean %.2f" % np.mean(errs))
import os, sys
sys.stdout.flush()
os._exit(0)   # app.close() can hang on Windows; results are already written
