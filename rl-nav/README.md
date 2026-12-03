# RL obstacle avoidance – branch `gabriele_rl`

Local navigation with reinforcement learning: the robot reaches a goal while avoiding
obstacles, using only the LiDAR, its estimated pose and its wheel encoders. The policy is
trained in a 2D simulator, then runs on the robot as a ROS 2 node that replaces the DWA
(`automatic` node).

Starting point: Yessine's prototype (`rl_nav.py`, `policy.npz`): actor-critic with TD(lambda),
numpy only, trained in an ideal simulator. This branch adds a more realistic simulator, new
trained policies, a safety filter, a ROS 2 node and the evaluation results.

## Files

| File | Role |
|---|---|
| `rl-nav/rl_nav.py` | original prototype: ideal simulator + actor-critic networks (`Agent`) |
| `rl-nav/sim_real.py` | realistic simulator: walls, U traps, LiDAR noise and lost beams, mounting error, command delay, wheel lag, speed errors, heading drift |
| `rl-nav/rl_nav_real.py` | commands: `selftest`, `train`, `eval`, `compare`, `run` (uses `Agent` from `rl_nav.py`) |
| `rl-nav/plot_results.py` | figures for the report, from `rl-nav/results/*.json` |
| `rl-nav/test_node_offline.py` | closed-loop test of the ROS node code without ROS |
| `rl-nav/policy.npz` | policy trained in the ideal simulator |
| `rl-nav/policy_mio.npz` | fine-tuning of `policy.npz` in the realistic simulator, 4000 updates (used on the robot) |
| `rl-nav/policy_zero8000.npz` | trained from scratch in the realistic simulator, 8000 updates |
| `rl-nav/results/` | evaluation results (JSON) and figures (PNG) |
| `…/robot/robot/rl_policy.py` | code shared by simulator and robot: LiDAR → 24 sectors, observation, policy, safety filter, mecanum kinematics |
| `…/robot/robot/rl_controller.py` | ROS 2 node |
| `…/robot/launch/robot_rl_launch.py` | robot stack with `rl_controller` instead of `automatic` |
| `…/robot/rl/policy_real.npz` | policy loaded by the node (copy of `policy_mio.npz`) |

`…/robot` = `robot_ws/src/robot`.

Developed first in Yessine's SLAM repository (branch `gabriele-rl`), then ported here.

## Method

- **Observation (29 values, robot frame):** 24 LiDAR sectors of 15° (closest return, clipped to 3 m),
  goal position (x, y) and distance, current velocity (vx, vy).
- **Action:** velocities (vx, vy) in [-0.4, 0.4] m/s; the robot translates, its heading is held constant.
- **Reward:** progress towards the goal, +10 on arrival, −10 on collision, small costs for time,
  proximity to obstacles (< 30 cm) and abrupt command changes.
- **Algorithm:** advantage actor-critic with TD(lambda) advantages (lambda = 0.9, gamma = 0.99),
  64 simulated robots in parallel, 32 steps per update, Adam.
- **Safety filter:** limits the speed towards any sector closer than 0.67 m, zero below 0.22 m;
  motion away from or along obstacles is not limited.

## Results (realistic simulator, same 500 random scenes)

| Policy | No filter: success / collision | Safety filter: success / collision |
|---|---|---|
| Trained in ideal sim (`policy.npz`) | 72.2 % / 23.4 % | 87.4 % / 1.8 % |
| Fine-tuning 4000 (`policy_mio.npz`) | 78.8 % / 18.2 % | **94.4 % / 1.0 %** |
| From scratch 8000 (`policy_zero8000.npz`) | 80.8 % / 19.0 % | 92.6 % / 1.6 % |

TD(0) / TD(lambda) / Monte Carlo, 2000 updates from scratch, mean ± std over 3 seeds (no filter):

| lambda | 0 (TD(0)) | 0.5 | 0.9 | 1 (≈ Monte Carlo) |
|---|---|---|---|---|
| success | 10.2 ± 3.8 % | 28.9 ± 1.9 % | 41.5 ± 3.4 % | 41.7 ± 8.2 % |
| collision | 30.6 ± 4.0 % | 41.0 ± 2.5 % | 46.4 ± 8.6 % | 48.5 ± 2.1 % |

Main findings:
- training in the realistic simulator improves the policy (93–94 % vs 87 % with the filter);
- with the same total budget, fine-tuning and training from scratch are equivalent (one seed each);
- the safety filter divides collisions by 12 to 18; without it every policy collides in 18–24 % of scenes;
- higher lambda learns faster; lambda = 0.9 and 1 are indistinguishable over 3 seeds;
- like the DWA, the policy is local: it can get stuck when the goal is behind a wall
  (corridor scene in `fig_scenes.png`), which is what the global planner (A*) is for.

Offline test of the node (100 scenes): 88–90 % success, 0 % collision. With a mirrored,
**uncalibrated** LiDAR: ~20 % success, ~63 % collision → the LiDAR orientation must be checked.

Limits: simulator parameters are estimates, not measurements on our robot; obstacles are 2D;
one seed for the policy comparison; nothing has been tested on the real robot yet.

## Reproduce (PC, from `rl-nav`)

```
python rl_nav_real.py selftest                                    # 4 x OK
python rl_nav_real.py eval --policy policy_mio.npz                # results table above (identical numbers)
python rl_nav_real.py train --updates 4000 --seed 0 --init policy.npz --policy policy_mio.npz   # 10-15 min
python rl_nav_real.py train --updates 8000 --seed 0 --policy policy_zero8000.npz               # 20-35 min
python rl_nav_real.py compare --updates 2000 --seeds 0 1 2 --lams 0 0.5      # two terminals in parallel
python rl_nav_real.py compare --updates 2000 --seeds 0 1 2 --lams 0.9 1
python rl_nav_real.py run --policy policy_mio.npz --scene u --png u.png      # one test scene
python plot_results.py                                            # figures in results/ (needs matplotlib)
python test_node_offline.py --policy policy_mio.npz --episodes 100
```

Training is deterministic: same seed, same results, also on another PC.

## Run on the robot

On the Raspberry Pi, in the team workspace:

```
git fetch && git checkout gabriele_rl
cd robot_ws
colcon build --packages-select msgs robot
source install/setup.bash
ros2 launch robot robot_rl_launch.py speed_scale:=0.5
```

Optional: start the global planner in another terminal (`ros2 run robot global_planner`); the node then
follows a point 0.8 m ahead on its path (`/robot/nav_path`) instead of aiming straight at the goal, which
avoids local dead ends such as the corridor scene.

Second terminal (same `source`): `ros2 run robot console`, then `resetpos` and `automatic 1.5 0`;
`manual` stops the robot. Never run `automatic` and `rl_controller` at the same time.

Launch arguments: `speed_scale` (0–1, default 0.5), `safety` (true), `lidar_angle_offset_deg` (0.0),
`lidar_angle_sign` (1.0 or -1.0), `policy_path` (default: installed `rl/policy_real.npz`).
Write numbers with a dot (`1.0`, not `1`).

**Before the first test, check the LiDAR orientation:** an object in front of the robot must be seen
at 0°, on its left at +90°. `lidar.py` currently starts the angles at 0 instead of `scan.angle_min`,
which may rotate the scan. Either fix `lidar.py` for all nodes, or pass the two calibration arguments.

Each run writes a CSV log in `~/rl_logs/`: time, pose, target, closest obstacle, policy command,
command after the safety filter, heading correction, whether the filter was active.

First tests, in this order: no obstacle and goal at 1.5 m, then one box on the path, then a wall.
Keep someone ready to type `manual`.

## Next steps

- LiDAR orientation check / `lidar.py` fix (with the group);
- first real tests and analysis of the CSV logs;
- measure the real delay and speed errors and adjust the simulator ranges;
- test the node with the A* path (`/robot/nav_path`) in the ROS simulation, then on the robot;
- compare RL and DWA on the same course: success, collisions, time.
