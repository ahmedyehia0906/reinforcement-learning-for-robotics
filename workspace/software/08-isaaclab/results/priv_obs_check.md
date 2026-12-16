# Check of the privileged critic inputs (Isaac Lab against the 07-privileged-critic MuJoCo env)

Deployed actor, 64 episodes of 10 s, kicks and a 0.3 N push at 2 s as in the parity check, no noise or randomization
(`priv_obs_check_mujoco.py`, `priv_obs_check_isaac.py`). RMS of each normalized input over all steps and episodes:

| input (normalization) | MuJoCo | Isaac Lab |
|---|---|---|
| x (/ 0.5 m) | 0.0317 | 0.1122 |
| y (/ 0.5 m) | 0.0000 | 0.0000 |
| forward velocity (/ 1 m/s) | 0.0077 | 0.0155 |
| yaw rate (/ 2 rad/s) | 0.0033 | 0.0013 |
| mass, friction, gain scale | 0 (randomization off) | 0 |

Scale and sign conventions agree (same order of magnitude, no wrong factors). The deployed actor drifts about 3.5 times more
in x in Isaac Lab than in MuJoCo, as in the parity check. With randomization on, mass, friction and gain are
(s - 1) / 0.2, (s - 1) / 0.5 and (s - 1) / 0.4 for the scales drawn at reset, exactly the 07 normalization.
