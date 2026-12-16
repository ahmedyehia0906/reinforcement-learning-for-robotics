# SPDX-License-Identifier: Apache-2.0
"""Dump the MJCF's physical parameters to assets/mjcf_reference.json (run with the MuJoCo Python)."""
import json
from pathlib import Path
import mujoco

HERE = Path(__file__).resolve().parent
MJCF = HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"
m = mujoco.MjModel.from_xml_path(str(MJCF))
out = {"timestep": m.opt.timestep, "bodies": {}, "joints": {}, "actuators": {}}
for n in ("chassis", "wheel_left", "wheel_right"):
    b = m.body(n)
    out["bodies"][n] = {"mass": float(m.body_mass[b.id]), "inertia": m.body_inertia[b.id].tolist(),
                        "com": m.body_ipos[b.id].tolist(), "pos_in_parent": m.body_pos[b.id].tolist()}
for n in ("left_wheel_joint", "right_wheel_joint"):
    j = m.joint(n)
    out["joints"][n] = {"axis": m.jnt_axis[j.id].tolist(), "damping": float(m.dof_damping[j.dofadr[0]]),
                        "frictionloss": float(m.dof_frictionloss[j.dofadr[0]]), "armature": float(m.dof_armature[j.dofadr[0]])}
for n in ("left_motor", "right_motor"):
    out["actuators"][n] = {"gear": float(m.actuator_gear[m.actuator(n).id][0])}
out["geom_friction"] = {g: m.geom(g).friction.tolist() for g in ("ground", "wheel_left_geom", "wheel_right_geom", "chassis_geom")}
(HERE / "assets").mkdir(exist_ok=True)
(HERE / "assets/mjcf_reference.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
