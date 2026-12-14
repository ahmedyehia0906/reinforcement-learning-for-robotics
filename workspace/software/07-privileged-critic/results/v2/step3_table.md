# Phase boundaries: last 10 iterations before vs first 10 after

`episodic_return` is the mean over episodes that ended in those iterations.

## Phase 4 -> 5

| metric | seed | baseline before | baseline after | privileged before | privileged after |
|---|---|---|---|---|---|
| value_loss | 42 | 4.478 | 2.741 | 3.603 | 2.267 |
| value_loss | 43 | 4.735 | 1.406 | 2.753 | 3.924 |
| value_loss | 44 | 2.87 | 3.032 | 3.092 | 2.823 |
| explained_variance | 42 | -0.4401 | 0.1071 | 0.6161 | 0.7373 |
| explained_variance | 43 | -0.1769 | 0.949 | 0.3191 | 0.5889 |
| explained_variance | 44 | 0.05613 | 0.4883 | 0.8459 | 0.7875 |
| approx_kl | 42 | 0.001029 | 0.008029 | 0.00288 | 0.009393 |
| approx_kl | 43 | 0.0009947 | 0.005768 | 0.002522 | 0.007045 |
| approx_kl | 44 | 0.002249 | 0.01186 | 0.002807 | 0.008442 |
| clipfrac | 42 | 0.001339 | 0.06979 | 0.01203 | 0.08926 |
| clipfrac | 43 | 0.001584 | 0.07354 | 0.007324 | 0.07526 |
| clipfrac | 44 | 0.009152 | 0.09417 | 0.01172 | 0.06978 |
| episodic_return | 42 | 8844 | 8895 | 9971 | 9975 |
| episodic_return | 43 | 9046 | 3561 | 9966 | 9963 |
| episodic_return | 44 | 9977 | 9975 | 9948 | 9953 |

## Phase 5 -> 6

| metric | seed | baseline before | baseline after | privileged before | privileged after |
|---|---|---|---|---|---|
| value_loss | 42 | 5.073 | 2.619 | 3.936 | 15.44 |
| value_loss | 43 | 2.905 | 3.718 | 3.022 | 6.688 |
| value_loss | 44 | 2.872 | 3.045 | 2.462 | 19.32 |
| explained_variance | 42 | -0.01059 | 0.3705 | 0.5657 | 0.3208 |
| explained_variance | 43 | 0.0554 | 0.5088 | 0.1713 | 0.7268 |
| explained_variance | 44 | -0.7669 | 0.1626 | 0.8891 | 0.5506 |
| approx_kl | 42 | 0.001156 | 0.008138 | 0.003072 | 0.7145 |
| approx_kl | 43 | 0.002418 | 0.007774 | 0.002115 | 0.007816 |
| approx_kl | 44 | 0.00259 | 0.01049 | 0.002674 | 0.4475 |
| clipfrac | 42 | 0.001417 | 0.07059 | 0.009341 | 0.1873 |
| clipfrac | 43 | 0.01111 | 0.07631 | 0.005373 | 0.05802 |
| clipfrac | 44 | 0.009763 | 0.07421 | 0.00902 | 0.1607 |
| episodic_return | 42 | 9938 | 5128 | 9972 | 1931 |
| episodic_return | 43 | 9935 | 4889 | 9960 | 2127 |
| episodic_return | 44 | 9982 | 9985 | 9970 | 1411 |
