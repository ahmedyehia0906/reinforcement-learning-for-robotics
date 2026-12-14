# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Shared paths and imports of the upstream modules."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOFTWARE = HERE.parent
CH04 = SOFTWARE / "04-domain-randomization"
FIRMWARE_SKETCH = CH04 / "balance_bot_fixes"
MJCF_PATH = HERE.parents[1] / "mechanical" / "FreeCAD" / "bala2-fire" / "bala2-fire-simplified.xml"

for p in (str(HERE), str(CH04), str(SOFTWARE)):
    if p not in sys.path:
        sys.path.append(p)
