# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Prepare (compile only, never upload) firmware for the two selected Isaac-trained policies:

  1. firmware/balance_bot_fixes_isaac_<variant>/  = the upstream balance_bot_fixes sketch with ONLY actor.h replaced
     (checked with a recursive diff);

The dashboard firmware that holds these next to the earlier policies is built by 07-privileged-critic/dashboard
(make_policies.py, flash.ps1). firmware/balance_bot_dashboard_isaac/ is an earlier four-policy version, kept as a record.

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
