# Phase boundaries: last 10 iterations before vs first 10 after

`episodic_return` is the mean over episodes that ended in those iterations.

## Phase 4 -> 5

| metric | seed | baseline before | baseline after | privileged before | privileged after |
|---|---|---|---|---|---|
| value_loss | 42 | 2.925 | 2.797 | 3.601 | 2.277 |
| value_loss | 43 | 7.362 | 3.983 | 2.966 | 3.856 |
| value_loss | 44 | 3.494 | 3.011 | 1.32 | 2.854 |
| explained_variance | 42 | 0.07358 | 0.4331 | 0.7518 | 0.7669 |
| explained_variance | 43 | -0.5247 | 0.1919 | 0.1527 | 0.8046 |
| explained_variance | 44 | 0.0002752 | 0.3994 | 0.6192 | 0.8158 |
| approx_kl | 42 | 0.001209 | 0.007866 | 0.002973 | 0.006286 |
| approx_kl | 43 | 0.002879 | 0.005919 | 0.0009667 | 0.003971 |
| approx_kl | 44 | 0.0003798 | 0.005983 | 0.002606 | 0.004815 |
| clipfrac | 42 | 0.0007355 | 0.08715 | 0.01028 | 0.07391 |
| clipfrac | 43 | 0.01373 | 0.06143 | 0.0006903 | 0.03752 |
| clipfrac | 44 | 0.0001953 | 0.05801 | 0.006629 | 0.04826 |
| episodic_return | 42 | 9970 | 5910 | 9960 | 9968 |
| episodic_return | 43 | 9963 | 9979 | 9967 | 9963 |
| episodic_return | 44 | 9926 | 9967 | 9930 | 9956 |

## Phase 5 -> 6

| metric | seed | baseline before | baseline after | privileged before | privileged after |
|---|---|---|---|---|---|
| value_loss | 42 | 5.359 | 6.331 | 2.273 | 3.778 |
| value_loss | 43 | 17.06 | 6.095 | 7.072 | 6.9 |
| value_loss | 44 | 3.349 | 5.305 | 5.061 | 3.802 |
| explained_variance | 42 | 0.3371 | 0.4 | 0.6975 | 0.6126 |
| explained_variance | 43 | 0.7677 | -0.04119 | 0.4703 | 0.6797 |
| explained_variance | 44 | 0.01349 | 0.5836 | 0.02756 | 0.6844 |
| approx_kl | 42 | 0.001501 | 0.00681 | 0.002062 | 0.03789 |
| approx_kl | 43 | 0.000717 | 0.05008 | 0.001892 | 0.02497 |
| approx_kl | 44 | 0.00149 | 0.006267 | 0.002609 | 0.006259 |
| clipfrac | 42 | 0.001392 | 0.05964 | 0.004597 | 0.1298 |
| clipfrac | 43 | 0.00166 | 0.09236 | 0.003898 | 0.07445 |
| clipfrac | 44 | 0.0009924 | 0.05089 | 0.004992 | 0.07369 |
| episodic_return | 42 | 9913 | 3341 | 4803 | 5995 |
| episodic_return | 43 | 1217 | 7052 | 9979 | 6594 |
| episodic_return | 44 | 9959 | 3553 | 9973 | 4205 |
