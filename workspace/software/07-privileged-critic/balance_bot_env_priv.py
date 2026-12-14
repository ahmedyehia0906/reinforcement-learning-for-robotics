# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Chapter-04 environment with 7 extra critic-only values appended to the observation.
Only _get_obs() is overridden, so reward, termination, reset and domain randomization are the
parent's. The extra values are noise-free and consume no random numbers.
"""
import numpy as np
from gymnasium import spaces

import common  # noqa: F401  (adds upstream folders to sys.path)
from balance_bot_env_dr import BalanceBotEnv, DomainRandomConfig  # noqa: F401

ACTOR_OBS_SIZE = 4
PRIV_OBS_SIZE = 7
PRIV_CLIP = 5.0


class PrivilegedBalanceBotEnv(BalanceBotEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        low, high = self.observation_space.low, self.observation_space.high
        self.observation_space = spaces.Box(
            np.concatenate([low, np.full(PRIV_OBS_SIZE, -PRIV_CLIP, np.float32)]),
            np.concatenate([high, np.full(PRIV_OBS_SIZE, PRIV_CLIP, np.float32)]),
            dtype=np.float32,
        )

    def _get_privileged(self):
        xmat = self.data.xmat[self._chassis_id].reshape(3, 3)
        forward_vel = np.dot(self.data.cvel[self._chassis_id][3:6], xmat[:, 0])
        mass = self.model.body_mass[self._chassis_id] / self._chassis_mass_orig
        friction = self.model.geom_friction[self._ground_id, 0] / self._ground_friction_orig
        gain = self.model.actuator_gear[self.left_motor_id, 0] / self._left_gear_orig
        values = np.array([
            self.data.qpos[0] / 0.5,
            self.data.qpos[1] / 0.5,
            forward_vel / 1.0,
            self.data.qvel[5] / 2.0,
            (mass - 1.0) / 0.2,
            (friction - 1.0) / 0.5,
            (gain - 1.0) / 0.4,
        ], dtype=np.float32)
        return np.clip(values, -PRIV_CLIP, PRIV_CLIP)

    def _get_obs(self):
        return np.concatenate([super()._get_obs(), self._get_privileged()])
