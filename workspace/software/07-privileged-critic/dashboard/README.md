# Balance bot dashboard: nine policies, live tuning, live plots, comparison

One firmware holds nine policies (the actors are 5 KB each, so memory is not a problem) and takes commands over
serial, so nothing needs re-flashing to switch policy or change a number.

| # | policy | what it is |
|---|---|---|
| 0 | `deployed` | `04-domain-randomization/balance_bot_fixes/actor.h`, assumed to be what was on the robot |
| 1 | `privileged_s44` | the first-round privileged-critic policy (best privileged seed) |
| 2 | `baseline_v2_s43` | best baseline retrained with separate gradient clipping |
| 3 | `isaac_baseline` | trained in Isaac Lab, baseline critic (`08-isaaclab`, 28M steps) |
| 4 | `isaac_privileged` | trained in Isaac Lab, privileged critic (`08-isaaclab`, 28M steps) |
| 5 | `enc1` | Isaac Lab, with the encoder counts as the wheel velocity (`vel_n` 1). Settings: `vel_n` 1, `alpha` 0 |
| 6 | `enc1_pen` | as 5, plus penalties on the change of the action and on the pitch rate. Settings: `vel_n` 1, `alpha` 0 |
| 7 | `enc4_pen` | encoder velocity over 4 steps, plus the penalties. Settings: `vel_n` 4, `alpha` 0 |
| 8 | `enc4_filt_pen` | as 7, plus the output filter in the loop. Settings: `vel_n` 4, `alpha` 0.70 |

## Use

```powershell
.\dashboard\start_dashboard.ps1        # starts the server (default COM6, change with -Port) and opens http://127.0.0.1:8765
```

Chrome or Edge. Keep the tab visible while the motors run: a hidden tab throttles its heartbeat and the robot stops.

- **MOTORS ON / STOP (space bar).** Motors are **off after every reset**. ON asks for confirmation. They also stop on
  tip (pitch beyond `tip_thr`, restart about 1 s after you hold it upright, as before), if the page's heartbeat stops
  for 1.5 s, and when the tab closes.
- **Policy buttons** switch live. Policies run even with motors off, so you can tilt the robot by hand and watch the
  action plots.
- **Tuning sliders**, applied immediately; defaults are the deployed sketch's values, shown next to any changed value
  and restorable per slider or with "Reset all":

  | name | effect | deployed value |
  |---|---|---|
  | `boost` | motor gain, scales every motor command | 1.0 |
  | `trim_l`, `trim_r` | extra gain on one motor | 1.0 |
  | `pitch_off` | added to pitch before the policy (rad) | 0.0 |
  | `deadband` | ignore small motor commands | 0.0 |
  | `alpha` | action low-pass (higher = smoother, more lag) | 0.0 |
  | `comp_alpha` | complementary filter (training used 0.99) | 0.99 |
  | `tip_thr` | motors stop beyond this pitch (rad) | 0.79 |
  | `dir_l`, `dir_r` | motor direction | -1, -1 |
  | `vel_n` | wheel velocity from the encoder counts of the last N steps of 5 ms (1-8). 1 is the original one-step difference; a larger N gives finer velocity steps (2.99 / N rad/s) at the cost of about N / 2 steps of delay. The telemetry shows the value the policy sees | 1 |

  Motor commands are clamped to +-1023 whatever the sliders say. Values reset to the defaults when the robot resets.
- **Plots:** pitch, pitch rate, left/right wheel velocity, policy action (before motor gain), 100 Hz, window 5-60 s,
  shaded while motors run, dashed line at a policy change. "Save plots as PNG" saves what you see.
- **Record:** name it, press Start, Stop. A CSV goes to `07-privileged-critic/hardware_logs/` (not in git) with every
  100 Hz row plus the parameter values in force at that moment, so a run is self-describing. Plot with:

```powershell
$py = "python"   # has matplotlib
& $py dashboard\plot_log.py hardware_logs\<file>.csv [--overlay other.csv] [--from 2 --to 12]
```

## Comparing the policies

The "Compare policies" panel runs a 30 s test on the selected policy and adds it to a table: time up, falls, pitch
wobble, wheel speed, drift and action change (medians over runs; the first second is left out), next to the simulation
fall rates. The last run of each policy is drawn on a shared scale.

1. Fix the floor, battery charge and tuning values. Results are grouped by tuning values, so changed settings never mix.
2. Pick a policy with the motors off, hold the robot upright, press "Run 30 s test", let go.
3. After 30 s the motors **stay on**: catch the robot or press STOP.
4. Repeat for every policy, then again in a different order (at least 3 runs each).

A test is discarded if the policy or a value changes, the motors are stopped, or the data stream breaks. Each test is
also recorded to `hardware_logs/` (unless you are already recording). Results live in the browser; "Download results
CSV" saves them.

## IMU calibration

Press **Calibrate IMU** with the robot lying on its screen (wheels up) on a level table, motors off. The robot settles for
1 s, records 5 s of raw IMU data and checks the result for 2 s. Gravity must read **-1 g on z** in this pose (0 elsewhere,
gyros 0). Nothing is stored until **Save to robot**; a report goes to `hardware_logs/calibration_<time>.json`.
**Restore previous calibration** undoes the last save. A run is rejected if the robot moved, is not screen down or is
tilted more than 8.6 degrees. Gyro z is reported but not required (balancing does not use it). A slope of the table goes
into accel x and y. Same maths as `cal_math.h` from the original calibration tool.

## Files

- `firmware/balance_bot_dashboard/`: sketch (`bala.cpp`/`bala.h` unchanged from upstream; `actor_N.h` generated by
  `make_policies.py` with renamed identifiers). The control loop, observation order and 200 Hz timing are the original's;
  measured loop time is 3.1 ms of 5 ms.
- `dashboard_server.py`: serial bridge and web server, pyserial only, listens on 127.0.0.1.
- `dashboard.html`: the page. `plot_log.py`, `start_dashboard.ps1`, `flash.ps1` (rebuild, stop the server, flash).

Opening the serial port resets the robot (DTR), so starting the server or reconnecting restarts the firmware, and
motors stay off.

## Notes

- The three-policy version was flashed 2026-12-15 over a COM port, same `m5stack_fire` / ESP32 core 3.3.12 as before. IMU calibration in NVS was kept
  (the firmware reports `calib=1`). If it were missing, motors would refuse to start.
- Battery voltage reads 0 on this unit; the level is shown.
- Protocol (921600 baud, text lines): see the header of the `.ino`.
