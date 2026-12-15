**Title:** Simulated wheel velocity is continuous, but the firmware's is quantized (observation, with data from one robot)

Hi Shawn, thanks for the series. This is an observation, not a bug report: the policies balance fine on my BALA2. I noticed a difference between the wheel-velocity input in simulation and on the robot, and thought the data might be useful.

**Firmware** (`bala2` sketch): `wheel_vel = delta_ticks * (2*pi/420) / 0.005`. With a 5 ms step one encoder tick is **2.99 rad/s**, so the input can only take values in steps of 2.99 rad/s (0, ±2.99, ±5.98, ...).

**Simulation:** `balance_bot_env_dr.py` reads the continuous `left_wheel_vel` / `right_wheel_vel` sensors and adds Gaussian noise (sigma 0.1 in the training config).

**What I measured on one robot** (two runs of 25-31 s, 100 Hz logs, motors on; files in my fork, link: FORK_URL, `workspace/software/07-privileged-critic/results/hardware/`):

| | exactly 0 | std (rad/s) | max abs (rad/s) | distinct values |
|---|---|---|---|---|
| robot (2 logs) | 61% and 67% | 3.2 and 3.3 | 15 and 18 | 9 |
| simulation, nominal gain/mass, no falls | 0% | 0.5 to 0.9 | 3 to 5 | thousands |

The robot's wheel velocities also show bursts of 12-18 rad/s that I did not see in simulation at nominal settings. I do not know the cause (quantization, motor gain, latency and friction are all candidates), and the sample is one robot with unrecorded floor and battery conditions.

**Why it may matter:** an offline replay of the logs through my trained actors suggests that a policy that reacts more strongly to wheel velocity twitches more on the robot (one tick moves its action by 0.10 to 0.15). Details: `results/hardware/quantization_check.md` in my fork.

**Option:** an encoder model in the environment, for example `vel = round(true_delta_ticks) * 2*pi/420/dt`, with the encoder counting ticks of the simulated wheel angle each step. (AntonSangho's fork, `AntonSangho/reinforcement-learning-for-robotics-nu54`, models encoder quantization and motor dynamics for a custom robot, which looks related.) I have not yet trained with this, so I can not say it improves anything; a closed-loop simulation test is my next step.
