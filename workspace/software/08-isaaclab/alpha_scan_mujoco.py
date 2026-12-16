# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"))
res = []
for th in np.linspace(-0.06, 0.06, 13):
    d = mujoco.MjData(m); d.qpos[3:7] = [np.cos(th/2), 0, np.sin(th/2), 0]; mujoco.mj_forward(m, d)
    for _ in range(4): mujoco.mj_step(m, d)
    res.append((th, d.qvel[4] / (4 * 0.005)))
print("MJ", [(round(a,3), round(b,2)) for a, b in res])
