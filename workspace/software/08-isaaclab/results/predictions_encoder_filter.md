# Predictions before training: encoder, output filter and smoothness penalties (2026-12-19)

Written before any of these runs started; not edited afterwards.

## What will be trained

Baseline critic, 3 seeds (0, 1, 2) each, 28M steps (7 phases of 4M), 32768 envs, the same recipe as E2. The only change is
the environment. Every change is off by default, so the old policies and the old results stay reproducible.

| name | wheel velocity the policy sees | output filter in the loop | action-change penalty | pitch-rate penalty |
|---|---|---|---|---|
| `enc1_pen` | encoder counts, 1 step (firmware default) | none | yes | yes |
| `enc4_pen` | encoder counts over 4 steps (`vel_n` 4) | none | yes | yes |
| `enc4_filt_pen` | encoder counts over 4 steps | alpha 0.7 | yes | yes |
| `enc1` | encoder counts, 1 step | none | no | no |

`enc1` shows what the encoder alone does; the other three add the penalties and, step by step, the window and the filter.

- Encoder: counts = floor(wheel angle / (2 pi / 420) + random phase), velocity = (counts now - counts N steps ago) x
  (2 pi / 420) / (N x 0.005 s), as in the firmware. No extra Gaussian noise on the wheel velocity.
- Filter: `filtered = alpha x filtered + (1 - alpha) x clip(policy output, -1, 1)`, as in the firmware, before the action
  delay and the motor noise.
- Action-change penalty: `0.05 x sum over both motors of (policy output now - policy output last step)^2` (output clipped
  to -1..1; zero on the first step of an episode).
- Pitch-rate penalty: `0.02 x max(|observed pitch rate| - 0.5 rad/s, 0)^2`. The existing reward had no term on pitch rate.
- Old policies kept for comparison: `deployed`, `baseline_v2_s43`, `privileged_s44`, `isaac_baseline`, `isaac_privileged`
  (E2 seeds 0 and 5). Nothing in `runs/isaac/e2_*` or `policies/` is changed.

## How they will be judged

New MuJoCo evaluation with the firmware's encoder, filter, deadband and boost (`eval_enc_filter.py`), seeds 3000+ (not
used for training or earlier evaluations), 10 episodes of 10 s per condition. Each new policy is run at the settings it was
trained for; each old policy is run at its defaults and at the settings tuned on the robot (boost 1.25, alpha 0.86,
deadband 0.21, `vel_n` 4). Metrics: falls, action change per 5 ms step of the command the motors get, pitch wobble, wheel
speed RMS, drift. Plants: nominal randomization, and weaker motors (extra gain 0.6 and 0.4, dead zone 0.05 and 0.10).

Seed selection inside a variant (fixed now): among seeds with no falls on the held-out evaluation, the lowest action
change; ties go to the lowest pitch wobble.

## Predictions

1. **`enc1` stays jerky.** Action change 0.15 to 0.30 per step at the default settings (old Isaac policies: 0.35 to 0.39,
   `deployed` 0.048). Confidence 70%. Reason: the policy still cannot know the true wheel speed, and nothing penalizes
   jerk.
2. **The penalties cut jerk a lot.** `enc1_pen` 0.03 to 0.10 (confidence 65%), at the cost of larger pitch wobble than
   `enc1` (more than 0.8 degrees against about 0.6). The ordering `enc1` > `enc1_pen` > `enc4_pen` > `enc4_filt_pen` in
   action change holds with 60% confidence.
3. **Best new variant against the old Isaac policies at their tuned settings.** Equal or lower action change AND lower pitch
   wobble AND lower wheel speed RMS: 50%. Lower action change at the new policy's own defaults than the old policy at
   its defaults: 90%.
4. **No tuning needed.** A new variant at default settings (`vel_n` 1, alpha 0) reaching `deployed`'s action change (0.048)
   or lower: 35%. With `vel_n` 4 and alpha 0.7 (`enc4_filt_pen`): 60%.
5. **Falls.** Zero falls on the nominal plants for every variant (90%). On weak motors with a dead zone the new
   policies fall no more often than the old Isaac ones (65%); the added lag of the filter is the likeliest cause of any
   extra falls.
6. **The penalty strengths are guesses.** If one variant becomes sluggish (pitch wobble above 3 degrees or falls on
   nominal plants), I will report it, and I will not retune the coefficients to make a result look better without
   saying so.
7. **Robot (not tested yet).** I expect the new policies to feel less jerky than the old Isaac ones at default settings
   (70%). Whether they beat the old tuned combination on the robot: 40%. Simulation was optimistic about roughness by about
   2 to 3x for the old tuned policies, so I expect the same here.
