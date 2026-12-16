# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""BALA2 articulation for Isaac Lab, converted from the URDF and corrected to match the MuJoCo MJCF."""
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

HERE = Path(__file__).resolve().parent
URDF = HERE.parents[1] / "mechanical" / "FreeCAD" / "bala2-fire" / "bala2-fire-simplified.urdf"

FRICTIONLOSS = 0.001  # N m, MJCF joint frictionloss (dry friction on each wheel joint)
# PhysX joint friction is a unit-less coefficient (static and dynamic). 0.0011 reproduces the MJCF's 0.001 N m frictionloss in
# ground-contact plant tests (friction_calibration in results/parity_report.md); it gives no friction in free fall.
JOINT_FRICTION = 0.0011
I_WHEEL_EFF = 4.5e-5 + 4.303e-6  # armature + wheel spin inertia, for the sticking estimate
GEAR = 0.05          # N m per unit action (MJCF motor gear)
WHEEL_RADIUS = 0.0225
AXLE_Z = 0.0225      # chassis origin height at reset (axle centre)

def make_urdf(wheel_collider: str = "mesh") -> Path:
    """The upstream URDF, with absolute-by-relative mesh paths; wheel_collider="cylinder" replaces the wheels' 48-sided
    polygon collision meshes by true cylinders (visuals stay the STL meshes)."""
    import re
    text = URDF.read_text()
    rel = "../../../mechanical/FreeCAD/bala2-fire/meshes/"
    text = text.replace('filename="meshes/', f'filename="{rel}')
    if wheel_collider == "cylinder":
        cyl = '<collision>\n      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>\n      <geometry><cylinder radius="0.0225" length="0.018"/></geometry>\n    </collision>'
        for w in ("wheel_left", "wheel_right"):
            pat = re.compile(r'(<link name="%s">.*?)<collision>.*?</collision>' % w, re.S)
            text = pat.sub(lambda m: m.group(1) + cyl, text, count=1)
    out = HERE / "assets" / f"bala2_{wheel_collider}.urdf"
    out.parent.mkdir(exist_ok=True)
    if not out.exists() or out.read_text() != text:   # avoid rewriting while another process reads it
        out.write_text(text)
    return out


def make_cfg(wheel_collider: str = "cylinder") -> ArticulationCfg:
    cfg = _BASE_CFG.copy()
    cfg.spawn = _BASE_CFG.spawn.replace(asset_path=str(make_urdf(wheel_collider)), usd_dir=str(HERE / "assets" / f"usd_{wheel_collider}_{__import__('os').getpid()}"),
                                        force_usd_conversion=True)
    return cfg


_BASE_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(URDF),
        usd_dir=str(HERE / "assets" / "usd"),
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=False,
        collider_type="convex_hull",
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, max_depenetration_velocity=1.0, enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, AXLE_Z), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    actuators={
        # Ideal torque source: no PD terms, the effort target is the torque (clipped at the motor limit).
        # Passive terms as in the MJCF: damping 0.001 (PhysX viscous friction), armature 4.5e-5. The MJCF's dry friction
        # (frictionloss 0.001 N m) is the PhysX joint friction coefficient JOINT_FRICTION (calibrated, see above).
        "wheels": IdealPDActuatorCfg(
            joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
            stiffness=0.0, damping=0.0, effort_limit=1.0, velocity_limit=1000.0,
            armature=4.5e-5, friction=JOINT_FRICTION, dynamic_friction=JOINT_FRICTION, viscous_friction=0.001,
        ),
    },
)


def coulomb_torque(omega, tau, dt):
    """Dry joint friction torque (MJCF frictionloss) to add to the effort: opposes motion with magnitude
    FRICTIONLOSS, and holds the joint (sticks) when the net torque is below it."""
    import torch
    stick = -(I_WHEEL_EFF * omega / dt + tau)
    return torch.clamp(stick, -FRICTIONLOSS, FRICTIONLOSS)


# Default: true-cylinder wheel colliders (see README: the 48-sided STL polygon gave PhysX rolling bumps that MuJoCo's soft
# contact smooths out; parity is much closer with cylinders). BALA2_MESH_CFG keeps the STL collision meshes.
BALA2_CFG = make_cfg("cylinder")
BALA2_MESH_CFG = make_cfg("mesh")
