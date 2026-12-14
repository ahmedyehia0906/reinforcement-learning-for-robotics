# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Copy the current sketch and replace only actor.h. Never compiles-and-uploads; no serial access.

    python prepare_firmware.py [--sketch path/to/current_sketch]
"""
import argparse
import filecmp
from pathlib import Path
import shutil
import subprocess

import common
from policy import actor_from_checkpoint, c_parity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sketch", type=Path, default=common.FIRMWARE_SKETCH)
    args = parser.parse_args()
    sketch = args.sketch.resolve()

    best = (common.HERE / "results" / "best_privileged.txt").read_text().strip()
    run = common.HERE / "runs" / best
    target = common.HERE / "firmware" / f"{sketch.name}_privileged"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(sketch, target)
    shutil.copyfile(run / "actor.h", target / "actor.h")

    comparison = filecmp.dircmp(sketch, target)
    _, mismatch, errors = filecmp.cmpfiles(sketch, target, comparison.common_files, shallow=False)
    assert mismatch == ["actor.h"] and not errors, (mismatch, errors)
    assert not comparison.left_only and not comparison.right_only

    error = c_parity(target / "actor.h", actor_from_checkpoint(run / "best_model.cleanrl_model"))
    assert error < 1e-5, error

    diff = subprocess.run(["diff", "-rq", str(sketch), str(target)],
                          capture_output=True, text=True).stdout
    (common.HERE / "results" / "firmware_diff.txt").write_text(
        f"seed/run used: {best}\nC parity max abs error: {error:.2e}\n\n$ diff -rq\n{diff}")
    print(diff)


if __name__ == "__main__":
    main()
