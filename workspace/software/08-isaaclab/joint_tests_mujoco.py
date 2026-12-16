# SPDX-License-Identifier: Apache-2.0
"""Free-fall joint tests, MuJoCo side (run with the MuJoCo Python). Robot at z = 1 m, so no ground contact."""
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"))
out = {}
for name, v0, ctrl in (("spindown", 20.0, 0.0), ("torque_step", 0.0, 1.0), ("small_torque", 0.0, 0.03), ("spin_slow", 3.0, 0.0)):
    d = mujoco.MjData(m)
    d.qpos[2] = 1.0
    d.qvel[6] = v0
    wl, wr, wy = [], [], []
    for i in range(100):
        d.ctrl[:] = [ctrl, 0.0]
        mujoco.mj_step(m, d)
        wl.append(d.qvel[6]); wr.append(d.qvel[7]); wy.append(d.qvel[4])
    out[name + "/wl"] = np.array(wl); out[name + "/wr"] = np.array(wr); out[name + "/chassis_wy"] = np.array(wy)
np.savez(HERE / "results/joint_tests_mujoco.npz", **out)
for k in ("spindown", "torque_step", "small_torque", "spin_slow"):
    print(k, "wl at 10/50/100:", out[k + "/wl"][[9, 49, 99]].round(3), "chassis wy 100:", out[k + "/chassis_wy"][99].round(4))
