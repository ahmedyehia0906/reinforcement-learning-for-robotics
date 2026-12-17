# Hardware protocol for the Isaac Lab-trained policies

**Update 2026-12-17:** use the five-policy dashboard in `07-privileged-critic/dashboard/` (slots 0-4: deployed,
privileged_s44, baseline_v2_s43, isaac_baseline, isaac_privileged) and its "Compare policies" panel. The slot numbers
and the four-policy sketch below are the earlier version.

Nothing in this folder has been flashed. This is the plan for a controlled session; run it once, in one sitting.

## What to flash

Firmware `08-isaaclab/firmware/balance_bot_dashboard_isaac/` (compiled, application image 547,248 bytes; build with
`prepare_hardware.py` or flash the build in `build/balance_bot_dashboard_isaac/`). It is the 07 dashboard sketch with four
policy slots; the control loop is untouched (`firmware/dashboard_diff.txt` shows the whole difference: the actor includes,
the policy count and names, one more `case` in the switch).

| slot | name | file |
|---|---|---|
| 0 | `deployed` | `04-domain-randomization/balance_bot_fixes/actor.h` (what is assumed to be on the robot) |
| 1 | `baseline_v2_s43` | `07-privileged-critic/policies/baseline_v2_s43_actor.h` (best MuJoCo-trained policy) |
| 2 | `isaac_baseline` | `policies/isaac_baseline_e2_s0_actor.h` (Isaac Lab, baseline critic, E2 seed 0) |
| 3 | `isaac_privileged` | `policies/isaac_privileged_e2_s5_actor.h` (Isaac Lab, privileged critic, E2 seed 5) |

The two Isaac policies were chosen only by the held-out rule in `selection_criterion.md` (Isaac-side evaluation, seed 2000).
If you prefer a one-policy sketch, `firmware/balance_bot_fixes_isaac_baseline/` and `..._privileged/` are the upstream
`balance_bot_fixes` sketch with only `actor.h` replaced (checked with a recursive diff; compiled, 504,048 bytes).

Use the dashboard as before: `start_dashboard.ps1` from `07-privileged-critic/dashboard/` (it talks the same serial protocol).
Motors are off at boot. Flash with `07-privileged-critic/dashboard/flash.ps1` after pointing it at the new sketch, or with
arduino-cli (`esp32:esp32:m5stack_fire`, ESP32 core 3.3.12, 4.0.0 does not build).

## Conditions to fix and write down before starting

- the same floor for every run (surface, tape mark for the start position), flat, no draught;
- a fully charged battery; note the battery voltage shown by the dashboard at the start and at the end;
- IMU calibration present (`calib=1` in the info line); same robot, same wheels, no loose parts;
- record the date, time, room temperature, the floor, and who did the push. Put it in a text file next to the logs.

## Settings

Two boost settings, everything else at the deployed defaults, not retuned between runs:

| block | boost | trims | deadband | pitch offset |
|---|---|---|---|---|
| A | 1.0 | 1.0 / 1.0 | deployed default | 0 |
| B | 1.24 | 1.0 / 1.0425 (the hand-tuned values of the first session) | 0.0053 | 0 |

Every CSV row already carries the parameters in force, so the log is self-describing; keep the file names as below.

## Order and repetitions

Per block: 3 rounds, 4 policies per round, 30 s hands-off each (24 runs of 30 s, about 25 minutes with resets).
The order alternates so that no policy is always first or last and battery sag is spread out:

| round | order (slots) |
|---|---|
| 1 | 0, 1, 2, 3 |
| 2 | 3, 2, 1, 0 |
| 3 | 1, 3, 0, 2 |

Do block A completely, then block B (or B then A on a second day; write which).

For each run: select the policy with the motors off, hold the robot upright near the tape mark, start recording
(label `b<boost>_r<round>_<policy>`, e.g. `b1.0_r2_isaac_baseline`), press MOTORS ON, let go, hands off for 30 s. At t = 15 s
(use a timer) apply one **gentle push**: one finger on the top of the chassis, forward, one short tap of the same size every
time (practise first with the deployed policy and keep the same tap). Label the push in the log by pressing a key or noting
the time. Stop recording at 30 s or at the first fall; if the robot falls, record how long it lasted and restart the next run.

## Metrics

`analyze_hardware.py` computes them from the CSVs (checked on the first-session logs):

| metric | meaning |
|---|---|
| time to fall | seconds from motors on to the first tipped state (30 s if it never fell) |
| drift | net wheel rotation (rad, left and right) and the equivalent distance (m) over the run |
| hunting | dominant frequency (Hz) and 95% range of the mean wheel velocity (rad/s) |
| action roughness | mean absolute change of the left action between 100 Hz rows |
| mean abs pitch | rad |

Report the three repetitions of each policy and block together (median and the individual values), not only the mean. One
fall in three is a result, not an outlier. Keep the raw CSVs; compare policies within a block only.

## What would count as a result

- The Isaac policies keep the robot up for 30 s in all three runs at both boosts: transfer works.
- Hunting amplitude and action roughness are lower than for `deployed` and `baseline_v2_s43` at the same boost.
- If they hunt or fall where the simulation says they should not, the likely causes are, in this order: wheel-velocity
  quantization (2.99 rad/s per step, not simulated), real motor friction against the simulated 0.001 N m dry friction
  (the Isaac policies may lean on the simulated deadband, see the report), motor gain and battery sag.
