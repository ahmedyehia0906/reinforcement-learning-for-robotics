# Results

Mean [min, max] over seeds.

| metric | baseline (n=3) | privileged (n=3) | deployed (n=1) |
|---|---|---|---|
| fall rate, whole grid | 0.260 [0.198, 0.308] | 0.372 [0.261, 0.451] | 0.206 [0.206, 0.206] |
| fall rate, training range | 0.007 [0.000, 0.022] | 0.132 [0.000, 0.222] | 0.000 [0.000, 0.000] |
| fall rate, outside training range | 0.522 [0.404, 0.606] | 0.623 [0.533, 0.690] | 0.421 [0.421, 0.421] |
| mean abs pitch (rad) | 0.052 [0.036, 0.068] | 0.057 [0.047, 0.066] | 0.041 [0.041, 0.041] |
| final drift (m) | 0.198 [0.060, 0.386] | 0.130 [0.045, 0.212] | 0.069 [0.069, 0.069] |
| mean abs action | 0.092 [0.061, 0.130] | 0.085 [0.071, 0.097] | 0.068 [0.068, 0.068] |
| fall rate, delay 2 steps | 0.000 [0.000, 0.000] | 0.067 [0.000, 0.100] | 0.100 [0.100, 0.100] |
| fall rate, delay 3 steps | 0.000 [0.000, 0.000] | 0.133 [0.000, 0.200] | 0.600 [0.600, 0.600] |
| largest push survived >=90% (N s) | 0.011 [0.007, 0.015] | 0.009 [0.003, 0.018] | 0.020 [0.020, 0.020] |

Best privileged seed (lowest grid fall rate): `privileged_s44` (0.261).
