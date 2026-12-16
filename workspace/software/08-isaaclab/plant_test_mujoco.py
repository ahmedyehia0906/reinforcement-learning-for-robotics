# SPDX-License-Identifier: Apache-2.0
"""Passive tilt test, MuJoCo side: chassis pitched by 0.15 rad about the axle, motors off, on the ground."""
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"))
import sys
if len(sys.argv) > 1 and sys.argv[1] == "nofric":
    m.dof_frictionloss[:] = 0.0
out = {}
for name, th, tau in (("tilt15", 0.15, 0.0), ("tilt03", 0.03, 0.0), ("torque_ground", 0.0, 0.0015), ("roll5", 0.0, 0.0), ("rest", 0.0, 0.0)):
    d = mujoco.MjData(m)
    d.qpos[3:7] = [np.cos(th / 2), 0, np.sin(th / 2), 0]
    if name == "roll5":
        d.qvel[6] = d.qvel[7] = 5.0
    mujoco.mj_forward(m, d)
    rec = []
    for i in range(200):
        d.ctrl[:] = [tau / 0.05, tau / 0.05]
        mujoco.mj_step(m, d)
        up_b = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, 1.0])
        rec.append([-np.arctan2(up_b[0], up_b[2]), d.qpos[0], d.qpos[2], d.qvel[6], d.qvel[4], d.qvel[0]])
    out[name] = np.array(rec)
np.savez(HERE / ("results/plant_mujoco_nofric.npz" if len(sys.argv) > 1 else "results/plant_mujoco.npz"), **out)
for k, v in out.items():
    print(k, "pitch@0,10,50,100,199", v[[0, 9, 49, 99, 199], 0].round(4), "x", v[[9, 49, 99, 199], 1].round(4))
