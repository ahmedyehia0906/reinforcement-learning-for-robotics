# Predictions (written 2026-12-16, before any Isaac Lab training; not edited afterwards)

What I know when writing this: the MuJoCo/CPU pipeline (8 envs per run, 6 runs in parallel, about 2 h for 28M steps
each, so roughly 4k steps/s per run); the MuJoCo robustness numbers (baseline whole-grid falls 0.26, privileged 0.37,
privileged loses mostly at gain 0.6); the stock Isaac Lab cartpole trains on this PC. I have not yet measured Isaac
Lab throughput for this robot, nor ported anything.

1. **Throughput.** Pure simulation with the 2-joint robot and a plane: 150-400k env-steps/s at 4096-16384 envs.
   Full training throughput (rsl_rl, 4096 envs, 24 steps per env): 60-150k steps/s, saturating between 4096 and 8192
   envs. That is about 15-35x one MuJoCo run's 4k steps/s. Memory is not the limit up to 16384 envs.
2. **Matched budget (28M steps).** One run takes 4-8 min of wall clock at the best env count (vs about 2 h).
   But with 4096 envs x 24 steps one iteration is ~98k samples, so 28M steps are only ~285 PPO iterations: sample
   efficiency per step will be worse than MuJoCo's 8-env setup. I expect the 4096-env runs to be *worse* than the
   MuJoCo-trained ones at equal steps (in-range falls around 0.05-0.15 instead of 0.01), and 512-1024 envs to be the
   best env count for quality per step, with the best-quality-per-wall-clock around 1024-2048 envs.
3. **Time to solution** ("solved": in-range falls <= 0.02 and whole-grid falls <= the MuJoCo baseline mean): Isaac
   reaches it in 10-30 min of wall clock, 5-10x faster than MuJoCo (about 1.5-2 h). Some seeds will not reach it
   within 28M steps.
4. **Privileged vs baseline with 10 seeds.** The privileged critic still loses or ties: I expect it worse than the
   baseline in-range and at gain 0.6 (about 65% confident that the rank test gives p < 0.1 in that direction), with a
   small effect on whole-grid falls. With many parallel envs the critic sees a more diverse batch, which might help it,
   so I leave 35% for "no difference".
5. **More scale (280M steps / largest env count).** In-range falls improve (toward 0.00-0.02) and seed spread shrinks;
   whole-grid falls plateau (the grid includes gains 0.4-0.5 that are outside the training distribution), so
   robustness outside the training range does not improve much. Push survival improves modestly.
6. **Sim-to-sim.** Isaac-trained policies lose some performance when evaluated in MuJoCo (whole-grid falls higher by
   0.03-0.10 than on the Isaac side) because of contact and actuation differences, and friction semantics.
7. **Effort.** The port plus parity check will take most of the hands-on time; PhysX contact on a 22.5 mm wheel
   with a mesh collider is the likeliest source of mismatch.
