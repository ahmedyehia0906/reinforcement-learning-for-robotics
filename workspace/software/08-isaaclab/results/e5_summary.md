**Ten times the steps made the policies worse, in both simulators.**

- In MuJoCo, whole-grid falls go from 0.000 to 0.130 (baseline) and 0.140 (privileged), almost all at low motor gain: 76%
  falls at gain 0.4, which is outside the training range. The survived push roughly halves.
- Inside Isaac Lab the damage is far larger: whole-grid falls of 0.39-0.86, with nearly every robot falling at motor gain
  0.6, which is inside the training range (`results/isaac_eval_seed1000_e5.json`).
- The one thing that did not get worse is tolerance of long action delays (no significant difference).
- Privileged and baseline do not differ at 280M either.
