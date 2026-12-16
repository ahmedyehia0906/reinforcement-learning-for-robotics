# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""BALA2 articulation for Isaac Lab, converted from the URDF and corrected to match the MuJoCo MJCF."""
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

HERE = Path(__file__).resolve().parent
URDF = HERE.parents[1] / "mechanical" / "FreeCAD" / "bala2-fire" / "bala2-fire-simplified.urdf"

GEAR = 0.05          # N m per unit action (MJCF motor gear)
WHEEL_RADIUS = 0.0225
AXLE_Z = 0.0225      # chassis origin height at reset (axle centre)

BALA2_CFG = ArticulationCfg(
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
        # Passive terms as in the MJCF: damping 0.001, frictionloss 0.001, armature 4.5e-5.
        "wheels": IdealPDActuatorCfg(
            joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
            stiffness=0.0, damping=0.0, effort_limit=GEAR, velocity_limit=1000.0,
            armature=4.5e-5, friction=0.001, viscous_friction=0.001,
        ),
    },
)
