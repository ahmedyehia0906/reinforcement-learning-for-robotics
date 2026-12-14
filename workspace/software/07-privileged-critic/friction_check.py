# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Show the friction MuJoCo actually uses for the wheel-ground contacts:  python friction_check.py"""
import mujoco
import numpy as np

import common


def check(fixed):
    for scale in (0.5, 1.0, 1.5):
        model = mujoco.MjModel.from_xml_path(str(common.MJCF_PATH))
        data = mujoco.MjData(model)
        ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        wheels = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"wheel_{side}_geom")
                  for side in ("left", "right")]
        model.geom_friction[ground, 0] *= scale
        if fixed:
            model.geom_priority[ground] = 1
        for _ in range(200):
            mujoco.mj_step(model, data)
            contacts = [data.contact[i] for i in range(data.ncon)
                        if ground in data.contact[i].geom and set(wheels) & set(data.contact[i].geom)]
            if contacts:
                break
        assert contacts, "no wheel-ground contact"
        used = sorted({round(float(c.friction[0]), 3) for c in contacts})
        print(f"  ground scale {scale}: ground geom {model.geom_friction[ground, 0]:.2f}, "
              f"wheel geom {model.geom_friction[wheels[0], 0]:.2f} -> contact friction {used}")
        yield scale, used[0]


if __name__ == "__main__":
    print(f"MuJoCo {mujoco.__version__}")
    print("Upstream model (only the ground geom is scaled):")
    upstream = dict(check(fixed=False))
    print("Fixed (ground geom has priority 1):")
    fixed = dict(check(fixed=True))
    assert np.isclose(upstream[0.5], upstream[1.0]), "expected scale 0.5 to have no effect upstream"
    assert np.isclose(fixed[0.5], 0.5 * fixed[1.0])
