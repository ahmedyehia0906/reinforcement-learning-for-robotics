# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Chapter-04 environment in which friction randomization also works below 1.0. Not used for training yet.

MuJoCo gives a contact the element-wise maximum of the two geoms' friction, unless one geom has a higher
priority, in which case that geom's friction is used. Giving the ground priority makes the randomized value
win. Wheels and ground share the other contact settings, so nothing changes at scale 1.0.
"""
import common  # noqa: F401
from balance_bot_env_dr import BalanceBotEnv, DomainRandomConfig  # noqa: F401


class FrictionFixedBalanceBotEnv(BalanceBotEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.geom_priority[self._ground_id] = 1
