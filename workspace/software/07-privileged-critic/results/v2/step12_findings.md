# Steps 1-2: what the evidence says about H1

See `predictions.md` for what was expected. **Verdict: not supported, apart from the dormant weights.**

| H1 prediction | observed |
|---|---|
| privileged mass, friction and gain weights stay at initialization until their phase | **Yes.** All identical to init at the end of phase 4; gain still identical at the end of phase 5 (all 3 seeds). |
| value-loss spike and explained-variance drop at the start of phase 5/6, privileged only | **No.** First 10 iterations of phase 6 vs last 10 of phase 5, value loss 2.3->3.8, 7.1->6.9, 5.1->3.8; explained variance 0.70->0.61, 0.47->0.68, 0.03->0.68 (seeds 42, 43, 44). Not clearly different from baseline. |
| smaller actor updates afterwards (lower approx_kl, clipfrac) | **No, the opposite.** At the start of phase 6 approx_kl is 0.038 / 0.025 / 0.0063 (privileged) vs 0.0068 / 0.050 / 0.0063 (baseline); clipfrac 0.13 / 0.074 / 0.074 vs 0.060 / 0.092 / 0.051. |
| critic takes a larger share of the gradient norm, actor step smaller than in baseline | **No.** Critic share is 0.49 / 0.75 / 0.98 (privileged) vs 1.00 / 0.04 / 0.92 (baseline). Actor step after the shared clip is 0.44 / 0.33 / 0.11 vs 0.04 / 0.50 / 0.20. |
| effect strongest in the failing seeds 42 and 43 | **No.** Their actor steps (0.44, 0.33) are larger than seed 44's (0.11). |

Shared clipping does shrink the actor step, in **both** variants: a separate clip would give 0.5 in every run. So it
is a property of the upstream trainer, not something particular to the privileged critic.

Limits: the value loss logged upstream is that of the last minibatch only, so it is noisy; the probe is one rollout
from one checkpoint per run (the best checkpoint of phase 5) and measures gradient norms, not Adam's update.
