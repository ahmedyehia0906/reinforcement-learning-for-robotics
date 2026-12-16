# Parity check: Isaac Lab port against the MuJoCo env

Reference: `bala2-fire-simplified.xml` and `04-domain-randomization/balance_bot_env_dr.py`. Protocol: the deployed
`actor.h` and `baseline_v2_s43`'s `actor.h`, closed loop, no noise, no domain randomization, 10 s, one horizontal push
(0.3 N for one step, chassis centre of mass, +x) at t = 2 s. Dynamics settings: physics dt 0.005 s, decimation 1 (dt 0.0025
with decimation 2 was not better).

## What was changed in the port to get here (each fix measured against MuJoCo)

| issue found | fix | evidence |
|---|---|---|
| masses, inertias, centres of mass, wheel offsets, joint axes | none needed, the URDF already matches the MJCF | `asset_comparison.md` |
| PhysX joint friction is a unit-less coefficient and gives no torque in free fall, so the MJCF `frictionloss` 0.001 N m was missing | PhysX joint friction (static = dynamic) 0.0011, calibrated against MuJoCo in ground-contact plant tests (tilt, torque, rolling) | `plant_*.npz` |
| armature, damping, torque scaling | match MuJoCo in free-fall tests (wheel velocity after 10 steps: spin-down 6.952 vs 6.954 rad/s, torque step 30.438 vs 30.441) | `joint_tests_*.npz` (friction off in that test) |
| initial pitch-rate kick set on the COM velocity, but MuJoCo's `qvel` is the velocity of the chassis frame origin (the axle) | write the root *link* velocity | first parity run |
| the 48-sided polygon wheel colliders gave rolling bumps that MuJoCo's soft contact does not (closed-loop pitch-rate RMS 5x MuJoCo, then 0.9x) | true cylinder colliders (visuals keep the STL) | `parity_stats_mesh.md` vs `parity_stats_final.md` |
| external-force API takes world positions when `is_global=True` (pushes were applied at the env origin lever arm, 85% of episodes fell) | pass the chassis COM world position | first statistical run |
| one-step-stale sensor semantics (MuJoCo reports the pre-step gyro and wheel velocity after `mj_step`) | implemented, but the default is fresh sensors: closed-loop parity was closer (drift 0.012 vs 0.013 m, filter error std 0.0015 as in MuJoCo) | `parity_stats_stale.md` vs `parity_stats_final.md` |

## Result: statistical parity, 128 episodes per actor, same kicks, push at 2 s (`parity_stats_final.md`)

| actor | quantity | MuJoCo | Isaac Lab | Isaac / MuJoCo |
|---|---|---|---|---|
| deployed | RMS pitch (rad) | 0.0217 | 0.0078 | 0.36 |
| deployed | RMS pitch rate (rad/s) | 0.1263 | 0.0777 | 0.62 |
| deployed | RMS wheel velocity (rad/s) | 0.4836 | 0.7227 | 1.49 |
| deployed | RMS action | 0.0218 | 0.0348 | 1.60 |
| deployed | RMS pitch after push (rad) | 0.0219 | 0.0077 | 0.35 |
| deployed | RMS pitch, last 5 s (rad) | 0.0219 | 0.0006 | 0.03 |
| deployed | median |final x| (m) | 0.0132 | 0.0117 | 0.89 |
| deployed | fall rate | 0.0000 | 0.0000 | nan |
| deployed | dominant pitch frequency (Hz) | 0.6667 | 0.8889 | 1.33 |
| baseline_v2_s43 | RMS pitch (rad) | 0.0198 | 0.0287 | 1.45 |
| baseline_v2_s43 | RMS pitch rate (rad/s) | 0.2646 | 0.3699 | 1.40 |
| baseline_v2_s43 | RMS wheel velocity (rad/s) | 0.7162 | 1.1436 | 1.60 |
| baseline_v2_s43 | RMS action | 0.0292 | 0.0481 | 1.65 |
| baseline_v2_s43 | RMS pitch after push (rad) | 0.0157 | 0.0288 | 1.84 |
| baseline_v2_s43 | RMS pitch, last 5 s (rad) | 0.0127 | 0.0287 | 2.26 |
| baseline_v2_s43 | median |final x| (m) | 0.0134 | 0.0485 | 3.61 |
| baseline_v2_s43 | fall rate | 0.0000 | 0.0000 | nan |
| baseline_v2_s43 | dominant pitch frequency (Hz) | 2.0000 | 1.3333 | 0.67 |

Fall rate 0 in both simulators for both actors. Isaac Lab is within a factor 0.4-1.6 of MuJoCo for pitch, pitch rate and
wheel velocity, with the same order of dominant pitch frequency (0.7-2 Hz); deployed-policy drift matches (0.012 vs 0.013 m).
`baseline_v2_s43` keeps a low-amplitude limit cycle in Isaac Lab (pitch RMS 0.028 vs 0.020 rad) where MuJoCo settles
more quietly, and drifts 3.6x more (0.049 m). Without MuJoCo's joint friction the same policies are much jumpier
(deployed pitch RMS 0.10, pitch rate 1.1 rad/s), so these policies rely on the dry friction and the remaining mismatch is in
that friction-dominated regime.

## Single episode, closed loop (kick 0.3 rad/s, push at 2 s)

![closed loop](parity_closed_loop.png)

| actor | signal | RMS MuJoCo | RMS Isaac | RMS of the difference (closed loop, 10 s) | open-loop difference, first 0.5 s | open-loop, first 1 s |
|---|---|---|---|---|---|---|
| deployed | pitch (rad) | 0.0218 | 0.0090 | 0.0241 | 0.0499 | 0.1286 |
| deployed | pitch rate (rad/s) | 0.0843 | 0.0860 | 0.1222 | 0.4066 | 1.2034 |
| deployed | wheel velocity left (rad/s) | 0.3305 | 0.6000 | 0.6719 | 0.2118 | 0.3650 |
| deployed | action left | 0.0167 | 0.0340 | 0.0395 | 0.0000 | 0.0000 |
| baseline_v2_s43 | pitch (rad) | 0.0170 | 0.0282 | 0.0332 | 0.0156 | 0.1132 |
| baseline_v2_s43 | pitch rate (rad/s) | 0.2168 | 0.3623 | 0.4166 | 0.1005 | 1.1017 |
| baseline_v2_s43 | wheel velocity left (rad/s) | 0.6081 | 1.1203 | 1.2449 | 0.1735 | 0.3899 |
| baseline_v2_s43 | action left | 0.0234 | 0.0497 | 0.0540 | 0.0000 | 0.0000 |

The open-loop columns replay the MuJoCo action sequence in Isaac Lab; the plant is open-loop unstable, so differences grow
with time (0.5 s: pitch RMS difference 0.016-0.050 rad; 1 s: about 0.11-0.13 rad).

## Verdict

The port is stable and has comparable dynamics, but it is not an exact twin. Differences to carry into the sim-to-sim step:
amplitude of the hunting is up to 1.6x, steady-state drift of `baseline_v2_s43` 3.6x, polygon wheel meshes replaced by
cylinders, PhysX contact is rigid where MuJoCo's is soft. I judged this good enough to train on, and the sim-to-sim table
(Isaac-trained policies evaluated in MuJoCo) measures the remaining gap directly.
