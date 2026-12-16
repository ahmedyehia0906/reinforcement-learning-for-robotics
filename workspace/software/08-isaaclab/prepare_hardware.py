# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Prepare (compile only, never upload) firmware for the two selected Isaac-trained policies:

  1. firmware/balance_bot_fixes_isaac_<variant>/  = the upstream balance_bot_fixes sketch with ONLY actor.h replaced
     (checked with a recursive diff);
  2. firmware/balance_bot_dashboard_isaac/        = the 07-privileged-critic dashboard sketch with four policy slots:
     0 deployed, 1 baseline_v2_s43, 2 isaac_baseline, 3 isaac_privileged. The control loop is unchanged: only the actor
     includes, the policy names and the policy switch differ (diff saved to firmware/dashboard_diff.txt).

Needs results/selected_policies.json (from select_policies.py). Run with any Python; compiles with arduino-cli.

    python prepare_hardware.py
"""
import filecmp
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent
FW = HERE / "firmware"
UPSTREAM = SOFT / "04-domain-randomization/balance_bot_fixes"
DASH07 = SOFT / "07-privileged-critic/dashboard/firmware/balance_bot_dashboard"
FQBN = "esp32:esp32:m5stack_fire"
ARDUINO = os.environ.get("ARDUINO_CLI", str(Path.home() / "bala2/tools/arduino-cli.exe"))
ARDUINO_DATA = os.environ.get("ARDUINO_DIRECTORIES_DATA", str(Path.home() / "bala2/arduino15-pinned"))

sel = json.loads((HERE / "results/selected_policies.json").read_text())
FW.mkdir(exist_ok=True)
report = []

# ---- 1. upstream sketch, only actor.h differs
for variant in ("baseline", "privileged"):
    src_actor = HERE / sel[variant]["actor_h"]
    target = FW / f"balance_bot_fixes_isaac_{variant}"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(UPSTREAM, target)
    # Arduino needs the .ino name to match the folder name
    ino_old = target / "balance_bot_fixes.ino"
    ino_new = target / f"balance_bot_fixes_isaac_{variant}.ino"
    shutil.move(ino_old, ino_new)
    shutil.copyfile(src_actor, target / "actor.h")
    cmp = filecmp.dircmp(UPSTREAM, target)
    _, mismatch, _ = filecmp.cmpfiles(UPSTREAM, target, cmp.common_files, shallow=False)
    assert mismatch == ["actor.h"], mismatch               # same files, only actor.h differs
    assert cmp.left_only == ["balance_bot_fixes.ino"] and cmp.right_only == [ino_new.name], (cmp.left_only, cmp.right_only)
    assert ino_old.name != ino_new.name and (UPSTREAM / ino_old.name).read_bytes() == ino_new.read_bytes()  # .ino content identical
    report.append(f"{target.name}: identical to balance_bot_fixes except actor.h (and the .ino file renamed to match the folder)")

# ---- 2. dashboard sketch with four policy slots
dash = FW / "balance_bot_dashboard_isaac"
shutil.rmtree(dash, ignore_errors=True)
shutil.copytree(DASH07, dash)
for f in dash.glob("actor_*.h"):
    f.unlink()
slots = [("deployed", SOFT / "04-domain-randomization/balance_bot_fixes/actor.h"),
         ("baseline_v2_s43", SOFT / "07-privileged-critic/policies/baseline_v2_s43_actor.h"),
         ("isaac_baseline", HERE / sel["baseline"]["actor_h"]),
         ("isaac_privileged", HERE / sel["privileged"]["actor_h"])]
for n, (name, src) in enumerate(slots):
    text = src.read_text()
    text, k = re.subn(r"\blayer(\d)_(weight|bias)\b", rf"a{n}_layer\1_\2", text)
    assert k > 6
    text = text.replace("actor_forward", f"actor{n}_forward")
    (dash / f"actor_{n}.h").write_text(f"// Policy {n}: {name}, copied from {src.name}\n" + text)
ino_old = dash / "balance_bot_dashboard.ino"
ino_new = dash / "balance_bot_dashboard_isaac.ino"
text = ino_old.read_text()
ino_old.unlink()
text = text.replace('#include "actor_2.h"', '#include "actor_2.h"\n#include "actor_3.h"')
text = re.sub(r'POLICY_NAMES\[NUM_POLICIES\] = \{[^}]*\}', 'POLICY_NAMES[NUM_POLICIES] = {"deployed", "baseline_v2_s43", "isaac_baseline", "isaac_privileged"}', text)
text = re.sub(r"(const int NUM_POLICIES\s*=\s*)\d+", r"\g<1>4", text) if re.search(r"NUM_POLICIES\s*=", text) else text.replace("#define NUM_POLICIES 3", "#define NUM_POLICIES 4")
text = text.replace("    case 2: actor2_forward(obs, out); break;", "    case 2: actor2_forward(obs, out); break;\n    case 3: actor3_forward(obs, out); break;")
ino_new.write_text(text)
# readable diff with relative paths: the sketch (.ino) only; actor_N.h differ by design (weights)
rel07 = "07-privileged-critic/dashboard/firmware/balance_bot_dashboard/balance_bot_dashboard.ino"
rel08 = "08-isaaclab/firmware/balance_bot_dashboard_isaac/balance_bot_dashboard_isaac.ino"
diff = subprocess.run(["diff", "-u", rel07, rel08], capture_output=True, text=True, cwd=str(SOFT)).stdout
(FW / "dashboard_diff.txt").write_text(diff)
report.append("balance_bot_dashboard_isaac: see firmware/dashboard_diff.txt")

# ---- compile only
env = dict(os.environ, ARDUINO_DIRECTORIES_DATA=ARDUINO_DATA)
for sketch in sorted(set(FW.glob("balance_bot_*_isaac*"))):
    if not sketch.is_dir():
        continue
    build = HERE / "build" / sketch.name
    shutil.rmtree(build, ignore_errors=True)
    r = subprocess.run([ARDUINO, "compile", "--fqbn", FQBN, "--output-dir", str(build), str(sketch)], capture_output=True, text=True, env=env)
    ok = r.returncode == 0
    binfile = build / f"{sketch.name}.ino.bin"
    report.append(f"compile {sketch.name}: {'OK' if ok else 'FAILED'} application image {binfile.stat().st_size:,} bytes" if ok else f"compile {sketch.name}: FAILED")
    if not ok:
        report.append(r.stdout[-1500:] + r.stderr[-1500:])
(FW / "prepare_report.txt").write_text("\n".join(report) + "\n")
print("\n".join(report))
