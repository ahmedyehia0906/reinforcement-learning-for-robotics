# Predictions for H1 (written before Steps 1-3; not to be edited afterwards)

2026-12-14. What I had already seen when writing this: the Task 1 results, the episodic-return learning curves and
each phase's best mean return. I had not looked at value loss, explained variance, KL, clip fraction, gradient
norms or first-layer weights.

H1: privileged inputs that are constant zero before phases 5/6 keep their initial critic weights; when they start
varying, the critic's loss spikes, and because actor and critic share one gradient-norm clip, the actor's update is
scaled down in the phases where it should learn weak motors.

## Step 1 (logs)

- **If H1 is true:** at the start of phase 5 and/or 6, privileged runs show a value-loss spike and an explained
  variance drop that baseline runs lack or show much less, followed by lower approx_kl and clipfrac than baseline.
  The effect is larger in privileged s42 and s43 (which failed at gain 0.6) than in s44 (which did not).
- **If H1 is false:** privileged and baseline look alike around those boundaries, or differences do not follow
  which seeds failed.

## Step 2 (gradient probe)

- **If H1 is true:** critic first-layer weights on mass and friction are identical to initialization at the end of
  phase 4, and those on motor gain also at the end of phase 5. In privileged runs the critic takes a clearly larger
  share of the total gradient norm than in baseline, giving a smaller clip factor and a smaller actor step.
- **If H1 is false:** the critic share, clip factor and actor step are similar between variants. In particular, if
  the critic already dominates the total norm in *both* variants, shared clipping throttles both alike and does not
  explain the difference.
- Expected either way: the dormant weights are unchanged, since an always-zero input gets an exactly zero gradient
  and Adam does not move a weight whose gradient has always been zero. This part alone would not confirm H1.

## Step 3 (fix)

- **If H1 is true:** privileged_v2 falls much less at gain 0.6 than Task 1's privileged runs, and is at least as
  good as baseline_v2 in range on all 3 seeds.
- **If H1 is false:** privileged_v2 still has seeds that fail at gain 0.6, or is no better than baseline_v2.
- Either way, separate clipping may change the baseline too, so baseline_v2 need not match Task 1's baseline.

## My prior

The dormant-weight part is very likely. I doubt that it is the main cause: the motor gain only starts varying in
phase 6, the spike should be short compared with 244 iterations, and 3 seeds can produce this gap by chance.
