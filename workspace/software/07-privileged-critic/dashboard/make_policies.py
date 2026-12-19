# SPDX-License-Identifier: Apache-2.0
"""Copy the actor.h files into the dashboard sketch under unique names (actor_0.h, actor_1.h, ...)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOFT = HERE.parents[1]
POLICIES = [
    ("deployed", SOFT / "04-domain-randomization/balance_bot_fixes/actor.h"),
    ("privileged_s44", HERE.parent / "policies/privileged_s44_actor.h"),
    ("baseline_v2_s43", HERE.parent / "policies/baseline_v2_s43_actor.h"),
    ("isaac_baseline", SOFT / "08-isaaclab/policies/isaac_baseline_e2_s0_actor.h"),
    ("isaac_privileged", SOFT / "08-isaaclab/policies/isaac_privileged_e2_s5_actor.h"),
    ("enc1", SOFT / "08-isaaclab/policies/enc1_s0_actor.h"),
    ("enc1_pen", SOFT / "08-isaaclab/policies/enc1_pen_s2_actor.h"),
    ("enc4_pen", SOFT / "08-isaaclab/policies/enc4_pen_s2_actor.h"),
    ("enc4_filt_pen", SOFT / "08-isaaclab/policies/enc4_filt_pen_s0_actor.h"),
]
OUT = HERE / "firmware/balance_bot_dashboard"

for n, (name, src) in enumerate(POLICIES):
    text = src.read_text()
    text, k = re.subn(r"\blayer(\d)_(weight|bias)\b", rf"a{n}_layer\1_\2", text)
    assert k > 6, (name, k)
    assert text.count("actor_forward") >= 1
    text = text.replace("actor_forward", f"actor{n}_forward")
    (OUT / f"actor_{n}.h").write_text(f"// Policy {n}: {name}, copied from {src.parent.name}/{src.name}\n" + text)
    print(n, name, src)
