| envs | sim only (steps/s) | training (steps/s) | seconds per PPO iteration | GPU memory (GB) | training vs one MuJoCo run | 28M steps takes |
|---|---|---|---|---|---|---|
| 64 | 3,257 | 2,765 | 0.56 | 3.4 | 1x | 168.8 min |
| 256 | 12,427 | 9,345 | 0.66 | 3.4 | 3x | 49.9 min |
| 1024 | 46,920 | 27,751 | 0.89 | 3.5 | 8x | 16.8 min |
| 4096 | 130,985 | 62,047 | 1.58 | 3.9 | 17x | 7.5 min |
| 8192 | 226,645 | 73,679 | 2.67 | 4.5 | 20x | 6.3 min |
| 16384 | 283,248 | 106,779 | 3.68 | 5.7 | 30x | 4.4 min |
| 32768 | 357,009 | 174,336 | 4.51 | 7.8 | 48x | 2.7 min |
| 65536 | 412,288 | 253,539 | 6.20 | 12.1 | 70x | 1.8 min |
| MuJoCo, one run | | 3,616 | | | 1x | 2.2 h |
| MuJoCo, 6 parallel runs | | 21,695 | | | 6x | 2.2 h for 6 runs |
