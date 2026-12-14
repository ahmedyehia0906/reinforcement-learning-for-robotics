# Gradient probe at the start of phase 6

Phase-5 checkpoint, one 8 x 2048 rollout with motor gain 0.6-1.0, 32 minibatches, no optimizer step. Medians over minibatches. `actor step` is the actor gradient norm after clipping: shared clip (as trained) against a separate clip (the proposed fix).

| run | critic norm | actor norm | total | critic share | clip factor | actor step, shared | actor step, separate |
|---|---|---|---|---|---|---|---|
| baseline s42 | 39 | 3.16 | 39.2 | 0.996 | 0.0128 | 0.0425 | 0.5 |
| baseline s43 | 0.325 | 6.93 | 6.93 | 0.0415 | 0.0721 | 0.5 | 0.5 |
| baseline s44 | 10.8 | 3.53 | 11 | 0.917 | 0.0454 | 0.199 | 0.5 |
| privileged s42 | 6.63 | 13.2 | 18.4 | 0.486 | 0.0272 | 0.437 | 0.5 |
| privileged s43 | 13.8 | 11.6 | 19.3 | 0.751 | 0.0259 | 0.33 | 0.5 |
| privileged s44 | 30.2 | 7.1 | 32 | 0.975 | 0.0156 | 0.11 | 0.5 |

# Critic first-layer weight norms on the privileged inputs

| seed | stage | x | y | fwd_vel | yaw_rate | mass | friction | gain |
|---|---|---|---|---|---|---|---|---|
| 42 | init | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 |
| 42 | end of phase 4 | 1.9173 | 3.3163 | 2.0654 | 1.9311 | 1.4142 (= init) | 1.4142 (= init) | 1.4142 (= init) |
| 42 | end of phase 5 | 2.2313 | 2.9644 | 1.9818 | 1.9965 | 1.3913 | 1.3756 | 1.4142 (= init) |
| 43 | init | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 |
| 43 | end of phase 4 | 3.3522 | 5.1626 | 1.9200 | 1.8143 | 1.4142 (= init) | 1.4142 (= init) | 1.4142 (= init) |
| 43 | end of phase 5 | 3.4240 | 5.3517 | 2.0076 | 1.7112 | 1.2640 | 1.3381 | 1.4142 (= init) |
| 44 | init | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 |
| 44 | end of phase 4 | 4.1702 | 3.3498 | 1.9759 | 1.8369 | 1.4142 (= init) | 1.4142 (= init) | 1.4142 (= init) |
| 44 | end of phase 5 | 3.7633 | 3.0542 | 2.1338 | 1.9986 | 1.3678 | 1.5770 | 1.4142 (= init) |
