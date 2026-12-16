| pipeline | variant | seed | first phase end that is 'solved' | wall-clock at that point | final (phase 7) in-range / whole-grid falls |
|---|---|---|---|---|---|
| MuJoCo / CPU (6 runs in parallel) | baseline | 42 | not within the 28M-step budget | - | 0.000 / 0.272 |
| MuJoCo / CPU (6 runs in parallel) | baseline | 43 | phase 6 | 111.1 min | 0.000 / 0.198 |
| MuJoCo / CPU (6 runs in parallel) | baseline | 44 | not within the 28M-step budget | - | 0.022 / 0.308 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 42 | not within the 28M-step budget | - | 0.222 / 0.451 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 43 | not within the 28M-step budget | - | 0.174 / 0.405 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 44 | not within the 28M-step budget | - | 0.000 / 0.261 |
| Isaac Lab (32768 envs) | baseline | 1 | phase 4 | 2.5 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | baseline | 2 | phase 4 | 2.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | baseline | 3 | phase 4 | 2.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 1 | phase 4 | 2.5 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 2 | phase 4 | 2.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 3 | phase 4 | 2.7 min | 0.000 / 0.000 |
