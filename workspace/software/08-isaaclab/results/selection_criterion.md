# Selection of the policy per variant for hardware (written before the E2 policies were evaluated; not edited afterwards)

The policy that goes to the robot is chosen **only from Isaac-side evaluation on a held-out seed (`eval_isaac.py --seed 2000`)**:
the MuJoCo evaluation (seed base 1000) is used for the final tables and is never used for selection, which avoids the
selection bias of the earlier rounds.

Rule, in order: lowest whole-grid fall rate; ties (several policies at the same rate) broken by the smaller mean final drift,
then by the smaller mean absolute action. One baseline and one privileged policy are chosen from the 10 seeds of E2.
