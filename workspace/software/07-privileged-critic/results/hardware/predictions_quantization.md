# Predictions for the quantization check (written before running it; not to be edited afterwards)

2026-12-15. Analysis only: no flashing, no training, no firmware changes.

**What I had already seen when writing this** (from the earlier hardware report): per-run summary statistics of the
two logs (mean absolute action change per logged sample 0.041 for `privileged_s44` against 0.028 for
`baseline_v2_s43`, each on its own closed-loop run), the plots, and the fact that logged wheel velocity only takes
multiples of 2.99 rad/s with 60-65% zeros. **Not seen:** any Jacobian, any replay of one log through another
policy, any smoothing counterfactual, any simulated wheel-velocity distribution.

**Hypothesis (H):** on the robot, wheel velocity is quantized in steps of 2.99 rad/s; the simulation gives a
continuous value plus sigma 0.1 noise. A policy that reacts more strongly to wheel velocity twitches more at each step.

Units: the logs are at 100 Hz (every second 5 ms control step), so "per step" below means per logged sample (10 ms).
A "jump" is a change of at least one tick (2.99 rad/s) in either wheel between consecutive logged samples.

## 1. Sensitivity (Jacobians at hardware operating points)

- `privileged_s44` has the larger wheel-velocity sensitivity: about 1.3 to 2 times that of `baseline_v2_s43`
  (probability 55%). The deployed actor is somewhere between them or lower.
- A one-tick change (2.99 rad/s) moves the action by roughly 0.05 to 0.15 for the privileged policy, which is the size
  of its typical action standard deviation (0.09). So a single tick is audible in the action.
- Pitch rate is the largest or second largest input sensitivity for all three policies.

## 2. Replay (each log through all three actors)

- Check: each policy replayed on its own log reproduces the logged action (mean absolute error below 0.003; the rest
  is the 0.0053 deadband and rounding of the logged inputs).
- On identical inputs, `privileged_s44` has the larger mean absolute action change than `baseline_v2_s43` on both
  logs, by a factor of 1.2 to 1.8 (probability 60%). This means the gap is at least partly in the policy, not only in
  the different robot behaviour.
- Jump steps are 25 to 45% of the samples and carry 55 to 80% of the total action change, for all actors.

## 3. Counterfactual (smoothed wheel velocity, trailing average over 4 and 8 logged samples)

- Smoothing lowers the action change for every policy, more for the privileged one (30 to 50% against 20 to 40%).
- The privileged-to-baseline gap shrinks by one third to one half but does **not** vanish, because pitch rate (gyro
  noise) also contributes. Zeroing wheel velocity entirely shrinks it further but not to zero.

## 4. Sim against real wheel-velocity inputs

- Real: about 60 to 65% exactly zero, all values on the 2.99 rad/s lattice, bursts up to 12 to 18 rad/s.
- Sim at nominal settings: continuous values, so only 5 to 20% within 0.1 rad/s of zero and none exactly zero.
  Comparable overall spread (standard deviation 1 to 4 rad/s), with smaller peaks than the robot's bursts.

## How I will judge H

- **Supported** if the privileged policy's wheel-velocity sensitivity is at least 1.3 times the baseline's, the
  privileged policy's action change on identical inputs is larger than the baseline's, and smoothing the wheel
  velocity removes at least half of that gap.
- **Partly supported** if only some of that holds (for example sensitivity is larger but smoothing removes under a
  half of the gap, pointing to pitch rate or the policies' dynamics).
- **Not supported** if the privileged wheel-velocity sensitivity is not larger, or the gap is unchanged by smoothing
  (shrinks by less than a quarter), or the replayed gap is absent on identical inputs.
- Whatever the outcome, one log per policy under unknown conditions limits it to a first look.
