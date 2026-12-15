**Title:** Friction randomization below 1.0 has no effect (BalanceBotEnv)

Hi Shawn, thanks for this series. While testing domain randomization I found that `friction_scale_range` values below 1.0 never reach the contact, so slippery floors are not trained.

**Where:** `04-domain-randomization/balance_bot_env_dr.py`, `reset()` (it scales only `geom_friction[ground]`), and the same code in the chapter-05 environment.

**Minimal reproduction** (MuJoCo 3.7.0, run from `workspace/`):

```python
import mujoco
m = mujoco.MjModel.from_xml_path('mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml'); d = mujoco.MjData(m)
m.geom('ground').friction[0] = 0.4
mujoco.mj_step(m, d)
print(d.contact.friction[:, 0])
```

Output: `[0.8 0.8 0.8 0.8]`

**Why:** for geoms of equal priority MuJoCo uses the element-wise maximum of the two geoms' friction. The wheels are at 0.8, so lowering only the ground changes nothing; raising it above 0.8 does work. With `(0.5, 1.5)`, roughly the lower half of the range is inactive.

**Suggested fix:** give the ground geom a higher priority so its friction is used:

```python
self.model.geom_priority[self._ground_id] = 1
```

(or `priority="1"` on the `ground` geom in the MJCF). Scaling the wheel geoms together with the ground would also work. Policies trained after the fix will see low-grip floors for the first time, so results may change.

Evidence and a fixed environment subclass: `workspace/software/07-privileged-critic/friction_check.py`, `results/v2/friction_check.txt` and `balance_bot_env_friction_fix.py` in my fork (link: FORK_URL).
