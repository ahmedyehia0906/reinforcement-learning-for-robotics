**Title:** Friction randomization below 1.0 has no effect (BalanceBotEnv)

Hi Shawn, thanks for this series. I noticed something small in the domain randomization and wanted to pass it on.

**Where:** `friction_scale_range` in `04-domain-randomization/balance_bot_env_dr.py`, and the same code in
`05-command-conditioning/balance_bot_env_cmd.py`. `reset()` scales only the ground geom's friction, so with
`(0.5, 1.5)` the values below 1.0 never reach the contact.

**Reproduction** (MuJoCo 3.7.0, run from `workspace/`):

```python
import mujoco
m = mujoco.MjModel.from_xml_path('mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml'); d = mujoco.MjData(m)
m.geom('ground').friction[0] = 0.4; mujoco.mj_step(m, d); print(d.contact.friction[:, 0])
```

Output:

```
[0.8 0.8 0.8 0.8]
```

**Why:** for geoms of equal priority, MuJoCo uses the element-wise maximum of the two geoms' friction. The wheels
stay at 0.8, so lowering only the ground changes nothing. Raising it above 0.8 does work.

**Suggested fix:** give the ground geom priority, so that its friction is the one used:

```python
self.model.geom_priority[self._ground_id] = 1
```

(or `priority="1"` on the `ground` geom in the MJCF). Scaling the wheel geoms together with the ground would also
work. Note that policies trained after the fix will see low-grip floors for the first time, so results may differ.
