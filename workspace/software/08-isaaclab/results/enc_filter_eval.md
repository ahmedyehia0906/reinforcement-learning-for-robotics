# Encoder, filter and smoothness penalties: firmware-style MuJoCo evaluation

Held-out seeds 3000+, 10 episodes of 10 s per cell. Action change = mean absolute change per 5 ms step of the command the
motors get (after filter, deadband and boost). Pitch wobble = standard deviation of pitch after 1 s. Drift = net wheel
travel in cm. Each policy runs at the settings in its name; new policies at the settings they were trained for.

## Plant: nominal

| policy | settings | falls | action change | pitch wobble (deg) | wheel RMS (rad/s) | drift (cm) |
|---|---|---|---|---|---|---|
| baseline_v2_s43 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.0314 | 1.03 | 0.88 | 3.0 |
| baseline_v2_s43 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| deployed @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.0676 | 1.33 | 1.15 | 8.4 |
| deployed @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 7/10 | 0.0092 | 10.98 | 7.19 | 12.5 |
| enc_enc1_pen_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0715 | 0.34 | 0.97 | 7.3 |
| enc_enc1_pen_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0584 | 0.41 | 0.80 | 4.3 |
| enc_enc1_pen_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0578 | 0.33 | 0.77 | 3.7 |
| enc_enc1_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.3780 | 0.99 | 2.82 | 6.5 |
| enc_enc1_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.4216 | 1.42 | 4.61 | 54.3 |
| enc_enc1_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.4101 | 1.31 | 3.79 | 38.7 |
| enc_enc4_filt_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 0/10 | 0.0151 | 0.19 | 0.46 | 1.1 |
| enc_enc4_filt_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 0/10 | 0.0143 | 0.20 | 0.42 | 1.2 |
| enc_enc4_filt_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 0/10 | 0.0160 | 0.19 | 0.53 | 2.0 |
| enc_enc4_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0430 | 0.30 | 1.85 | 34.2 |
| enc_enc4_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0482 | 0.33 | 1.20 | 20.2 |
| enc_enc4_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.0498 | 0.29 | 1.68 | 34.4 |
| isaac_baseline @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.4176 | 0.73 | 1.77 | 3.4 |
| isaac_baseline @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0099 | 1.15 | 0.76 | 2.2 |
| isaac_privileged @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.4306 | 0.89 | 2.01 | 2.6 |
| isaac_privileged @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0104 | 1.19 | 0.85 | 1.4 |
| privileged_s44 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.1125 | 0.73 | 1.62 | 24.5 |
| privileged_s44 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 4/10 | 0.0093 | 10.55 | 7.84 | 9.6 |
| enc_enc1_pen_s0 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 2/10 | 0.0710 | 1.83 | 3.81 | 46.9 |
| enc_enc1_pen_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 2/10 | 0.0761 | 1.88 | 3.03 | 37.7 |
| enc_enc1_pen_s2 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.0651 | 1.24 | 2.57 | 38.4 |
| enc_enc1_s0 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.1567 | 0.41 | 0.92 | 4.3 |
| enc_enc1_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2486 | 0.90 | 1.78 | 7.2 |
| enc_enc1_s2 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2117 | 0.50 | 1.34 | 2.6 |
| enc_enc4_filt_pen_s0 **(selected)** | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 0/10 | 0.0086 | 0.60 | 0.61 | 2.9 |
| enc_enc4_filt_pen_s1 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 0/10 | 0.0095 | 0.55 | 0.82 | 9.3 |
| enc_enc4_filt_pen_s2 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 0/10 | 0.0092 | 0.48 | 0.72 | 4.4 |
| enc_enc4_pen_s0 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 3/10 | 0.0274 | 1.89 | 6.42 | 87.6 |
| enc_enc4_pen_s1 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 1/10 | 0.0266 | 1.42 | 5.13 | 67.6 |
| enc_enc4_pen_s2 **(selected)** | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.0259 | 0.49 | 4.69 | 93.3 |

## Plant: weak_motor

| policy | settings | falls | action change | pitch wobble (deg) | wheel RMS (rad/s) | drift (cm) |
|---|---|---|---|---|---|---|
| baseline_v2_s43 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| baseline_v2_s43 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| deployed @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| deployed @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| enc_enc1_pen_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 9/10 | 0.0962 | 6.34 | 9.28 | 160.5 |
| enc_enc1_pen_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | 0.0743 | 8.70 | 10.47 | - |
| enc_enc1_pen_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 9/10 | 0.1145 | 6.29 | 7.72 | 104.9 |
| enc_enc1_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.2327 | 0.44 | 1.00 | 9.2 |
| enc_enc1_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.2048 | 0.33 | 0.77 | 2.7 |
| enc_enc1_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.1682 | 0.27 | 0.69 | 1.3 |
| enc_enc4_filt_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 4/10 | 0.0142 | 2.93 | 3.56 | 60.2 |
| enc_enc4_filt_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 0/10 | 0.0154 | 1.68 | 1.97 | 38.3 |
| enc_enc4_filt_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 1/10 | 0.0152 | 1.85 | 3.12 | 54.9 |
| enc_enc4_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 8/10 | 0.0370 | 5.60 | 8.57 | 148.8 |
| enc_enc4_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 6/10 | 0.0362 | 4.33 | 9.99 | 175.3 |
| enc_enc4_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 6/10 | 0.0330 | 4.13 | 9.47 | 149.4 |
| isaac_baseline @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.1887 | 0.38 | 0.79 | 1.3 |
| isaac_baseline @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0204 | 1.06 | 0.73 | 5.2 |
| isaac_privileged @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2184 | 0.48 | 0.87 | 1.2 |
| isaac_privileged @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0181 | 1.15 | 0.73 | 3.4 |
| privileged_s44 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| privileged_s44 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| enc_enc1_pen_s0 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_pen_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_pen_s2 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_s0 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2455 | 0.46 | 1.57 | 24.8 |
| enc_enc1_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2109 | 0.42 | 1.19 | 14.8 |
| enc_enc1_s2 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.1023 | 0.43 | 0.75 | 4.2 |
| enc_enc4_filt_pen_s0 **(selected)** | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 10/10 | 0.0043 | 19.82 | 8.04 | - |
| enc_enc4_filt_pen_s1 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 8/10 | 0.0086 | 4.71 | 5.24 | 83.2 |
| enc_enc4_filt_pen_s2 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 10/10 | 0.0055 | 16.35 | 9.86 | - |
| enc_enc4_pen_s0 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | 0.0187 | 12.84 | 11.28 | - |
| enc_enc4_pen_s1 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | 0.0114 | 16.02 | 12.99 | - |
| enc_enc4_pen_s2 **(selected)** | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | 0.0164 | 13.98 | 10.16 | - |

## Plant: weaker_motor

| policy | settings | falls | action change | pitch wobble (deg) | wheel RMS (rad/s) | drift (cm) |
|---|---|---|---|---|---|---|
| baseline_v2_s43 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| baseline_v2_s43 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| deployed @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| deployed @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| enc_enc1_pen_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | - | - | - | - |
| enc_enc1_pen_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | - | - | - | - |
| enc_enc1_pen_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | - | - | - | - |
| enc_enc1_s0 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.3577 | 0.52 | 1.74 | 27.7 |
| enc_enc1_s1 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.3274 | 0.49 | 1.24 | 16.4 |
| enc_enc1_s2 @boost1.5 (post hoc) | vel_n 1, alpha 0.00, deadband 0.00, boost 1.50 | 0/10 | 0.2076 | 0.55 | 1.00 | 8.5 |
| enc_enc4_filt_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 10/10 | 0.0055 | 23.63 | 7.77 | - |
| enc_enc4_filt_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 10/10 | 0.0056 | 11.19 | 10.45 | - |
| enc_enc4_filt_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.70, deadband 0.00, boost 1.50 | 10/10 | 0.0070 | 20.07 | 9.86 | - |
| enc_enc4_pen_s0 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | 0.0076 | 16.65 | 11.69 | - |
| enc_enc4_pen_s1 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | 0.0000 | 3.66 | 13.10 | - |
| enc_enc4_pen_s2 @boost1.5 (post hoc) | vel_n 4, alpha 0.00, deadband 0.00, boost 1.50 | 10/10 | 0.0000 | 13.29 | 12.24 | - |
| isaac_baseline @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 3/10 | 0.2106 | 2.01 | 1.31 | 7.6 |
| isaac_baseline @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0357 | 1.07 | 1.05 | 14.0 |
| isaac_privileged @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 0/10 | 0.2002 | 1.01 | 0.94 | 2.3 |
| isaac_privileged @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 0/10 | 0.0279 | 1.20 | 0.86 | 4.2 |
| privileged_s44 @default | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| privileged_s44 @robot-tuned | vel_n 4, alpha 0.86, deadband 0.21, boost 1.25 | 10/10 | - | - | - | - |
| enc_enc1_pen_s0 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_pen_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_pen_s2 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc1_s0 **(selected)** | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | 0.1342 | 6.65 | 4.45 | - |
| enc_enc1_s1 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 4/10 | 0.2455 | 2.13 | 2.84 | 41.9 |
| enc_enc1_s2 | vel_n 1, alpha 0.00, deadband 0.00, boost 1.00 | 7/10 | 0.1877 | 3.73 | 3.85 | 52.8 |
| enc_enc4_filt_pen_s0 **(selected)** | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc4_filt_pen_s1 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc4_filt_pen_s2 | vel_n 4, alpha 0.70, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc4_pen_s0 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc4_pen_s1 | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |
| enc_enc4_pen_s2 **(selected)** | vel_n 4, alpha 0.00, deadband 0.00, boost 1.00 | 10/10 | - | - | - | - |

## New variants, mean over seeds (nominal plant)

| variant | seeds | falls (total) | action change | pitch wobble (deg) | wheel RMS | drift (cm) |
|---|---|---|---|---|---|---|
| enc_enc1 | 3 | 0 | 0.2057 | 0.60 | 1.35 | 4.7 |
| enc_enc1_pen | 3 | 4 | 0.0707 | 1.65 | 3.14 | 41.0 |
| enc_enc4_filt_pen | 3 | 0 | 0.0091 | 0.54 | 0.72 | 5.5 |
| enc_enc4_pen | 3 | 4 | 0.0266 | 1.27 | 5.41 | 82.8 |
