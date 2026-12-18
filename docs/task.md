# Task definition: imitation-learning pick-and-place

Status: draft v1 (2026-12-17). Values marked **[verify]** must be checked against the code or the docs before use.
Values marked **[proposed]** are starting points that can be changed, but every change gets a line in the changelog at the bottom.

## 1. Task

A robot arm with a two-finger parallel gripper picks up a single 4 cm cube from a table and places it inside a fixed open box.
An episode ends with success, failure or a timeout.

Two phases use the same contract:

- **Phase A (gym_hil warm-up):** the ready-made LeRobot MuJoCo scene `gym_hil` with a Franka Panda, keyboard teleop and LeRobot's own recorder. The aim is to see the full record → train → evaluate loop once. The gym_hil scene and success check are used as they are, and its values are written down below.
- **Phase B (own system):** my own MuJoCo scene, ROS 2 nodes, rosbag2 recording, my own quality check and conversion to LeRobotDataset. All the numbers below for Phase B are mine.

## 2. Scene (Phase B)

| Item | Definition |
|---|---|
| Arm | Universal Robots UR5e (6 joints), from MuJoCo Menagerie |
| Gripper | Robotiq 2F-85 two-finger parallel gripper (85 mm max opening, so the 40 mm cube fits), from MuJoCo Menagerie |
| Cube | 0.04 m edge, rigid, mass **[proposed]** 0.05 kg. Number of cubes and colors: **[decide]** (see the open question) |
| Box | open-top, fixed pose, inner size **[proposed]** 0.12 × 0.12 m, wall height 0.05 m |
| Table | flat, fixed; the **table frame** is at the table surface, x forward, y left, z up |
| Cameras | simulated Intel RealSense D455: MuJoCo cameras set to the D455 color field of view (about 90° × 65° **[verify]** against Intel's datasheet). One fixed front camera that sees the cube area and the box, plus one on the wrist. On a real arm, a D455 is large for a wrist mount, so a smaller RealSense may replace it there. |

## 3. Initial conditions and randomization

| Quantity | Phase A | Phase B |
|---|---|---|
| Arm start | gym_hil default reset pose **[verify]** | fixed home joint configuration, written in the config |
| Cube x, y (table frame) | gym_hil default range **[verify]** | nominal point ± 0.05 m in x and y, uniform **[proposed]** |
| Cube yaw | gym_hil default **[verify]** | uniform in [−π/4, +π/4] rad (a cube looks the same every 90°) |
| Box pose | fixed | fixed, 0.15 m or more from the cube area so they never overlap |
| Randomness | `env.reset(seed=s)` | one seed per episode drives all random values |

The cube does not move on its own during an episode. A moving cube (conveyor) is a later version (see section 8).

## 4. Success criterion (checked by a script)

An episode is a **success** if all of these hold at the end of the episode, using the simulator's true poses:

1. The cube center is inside the box's inner footprint with at least 0.01 m margin to every wall (x and y).
2. The cube center height is below the box rim and the cube rests on the box floor (z within 0.005 m of the expected resting height).
3. The gripper is not touching the cube (no finger–cube contact in MuJoCo), so the cube was released.
4. The cube speed is below 0.01 m/s for at least 0.5 s (it has come to rest).
5. All of the above are reached within the time limit: **60 s maximum** (my cycle-time goal). The typical demo target is 20 s or less.

Phase A uses gym_hil's built-in success signal **[verify: what does it check?]**. The Phase B check above is the one used for all reported results.

**Real robot (later):** there are no true poses, so success is decided by a top-down camera check of the box region plus a human label per episode. The two are compared to measure how reliable the automatic check is.

## 5. Failure modes (for check_episodes.py and failure analysis)

Task failures:
- timeout (more than 60 s)
- failed grasp: gripper closes but the cube is not lifted
- cube dropped outside the box, or knocked off the table
- cube pushed away before grasping
- collision of the arm or gripper with the box walls
- cube lands on the box rim or leaning against a wall (fails condition 1 or 2)

Data failures:
- dropped camera frames or gaps between timestamps larger than 1.5 × the expected period
- streams with different lengths or start/end times that do not line up
- episode length outliers (much shorter or longer than the median)
- missing metadata (no seed, no success flag)

## 6. Data per episode (Phase B)

All time series use **one clock: simulation time** (ROS `use_sim_time`).

| Stream | Type / shape | Rate |
|---|---|---|
| `observation.images.front` | RGB, 640 × 480 (a standard D455 color mode **[verify]**) | 30 Hz |
| `observation.images.wrist` | RGB, 640 × 480 | 30 Hz |
| front depth (optional) | 16-bit depth, 640 × 480, recorded for later; not a policy input in v1 | 30 Hz |
| `observation.state` | 6 UR5e joint positions (rad) + gripper opening (m) | control rate |
| joint velocities | rad/s, for analysis | control rate |
| end-effector pose | position (m) + quaternion, for analysis | control rate |
| `action` (teleop) | end-effector delta (dx, dy, dz in m) + gripper command (open/close) | control rate |
| commanded joint targets | output of IK, rad | control rate |
| timestamps | sim time (s) for every message | per message |

Control rate: **[proposed]** 10 Hz to start, the same as the gym_hil example config.
I record **both** the end-effector deltas and the joint targets from IK, so I can choose which one is the policy's `action` later without recording again.

**Metadata per episode:**
`episode_id`, `seed`, initial cube pose (x, y, yaw), box pose, `success` (true/false), `failure_reason` (from section 5, or empty), duration (s), operator, date, git commit hash, software versions (MuJoCo, LeRobot, ROS 2 distro).

Why the seed: with the same seed the same start position comes back, so a failed episode can be replayed for debugging, and every policy is evaluated on exactly the same positions.

## 7. Evaluation protocol

- **20 trials**, one per seed from a fixed list (for example seeds 10000–10019).
- **Training seeds and evaluation seeds never overlap**, so the policy is never tested on a start position it was trained on.
- Same success check (section 4) and the same 60 s limit for every trial and every policy.
- Report: success rate (x/20), mean and spread of the time to success, a count per failure mode, and a video of at least one success and one failure.
- Numbers are only filled in after they are measured.

## 8. Later versions (not part of v1)

- **v2: color sorting.** Cubes of two or more colors, one box per color, and the color decides the target box.
- **v3: classical baseline.** Color detection + IK pipeline without learning, compared with the learned policy on the same 20 seeds (success rate and cycle time).
- **v4: conveyor.** The cube arrives on a moving belt and must be picked while it moves.
- **Real arm,** if I get access.

## Changelog

- 2026-12-17: first draft.
- 2026-12-17: Phase B arm set to UR5e + Robotiq 2F-85. Cameras set to simulated RealSense D455 (640 × 480 RGB, optional depth). Open: number of cubes per episode.
