# Results

Only measured numbers. Every result lists what was trained and how it was evaluated, so it can be reproduced.

## Phase A: gym_hil pick-and-lift (Franka Panda, single cube)

### Setup

| Item | Value |
|---|---|
| Environment | `gym_hil/PandaPickCubeBase-v0` via our registration: random cube position (x 0.30–0.50 m, y −0.15–+0.15 m), 300-step limit (30 s at 10 FPS) |
| Success | gym_hil's built-in check: cube lifted more than 10 cm |
| Observations | front + wrist camera (128 × 128 RGB), 18-dim robot state |
| Action | end-effector delta (x, y, z) + gripper command |
| Seeds | training 0–49, validation 20000+, test 10000+ (never overlapping) |
| Seed handling | `np.random.seed(s)` before `env.reset(seed=s)` (gym_hil 0.1.14 seed bug, see known_issues.md) |

### Data

| Dataset | Source | Episodes | Successful | Frames |
|---|---|---|---|---|
| `gym_hil_demos_v1` | keyboard teleop | 20 | 5 | 5048 |
| `gym_hil_demos_v2` | keyboard teleop | 20 | 3 | not recorded here |
| `scripted_demos_v1` | scripted demonstrator (true cube position, state machine + P-controller), only successes saved | 50 | 50 | 1936 |

Scripted demonstrator on its own: 20/20 on seeds 0–19, 28–60 steps per success.

### Training: `act_scripted_v1`

ACT, trained on `scripted_demos_v1`; chunk_size 20, batch size 8, 30,000 steps (about 124 epochs), train seed 1000, learning rate 1e-5, ResNet-18 backbone (ImageNet-pretrained). Training time: 19.5 min on an RTX 5050 Laptop (8 GB).

| Step | 200 | 30,000 |
|---|---|---|
| l1_loss | 0.583 | 0.055 |
| kld_loss | 0.275 | 0.000 |

kld_loss went to 0: the scripted demos are deterministic, so the VAE has no style variation to encode.

### Checkpoint sweep (test seeds 10000–10019, n_action_steps = 20)

| Checkpoint | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| Success | 5/20 | 8/20 | 9/20 | 7/20 | 9/20 | 9/20 |

Plateau from 10k on, no sign of overfitting. Training length was not the bottleneck.

### n_action_steps (checkpoint 30k)

Tried on test seeds before the validation split was introduced (for transparency):

| n_action_steps | 1 | 5 | 20 |
|---|---|---|---|
| Test seeds 10000–10019 | 6/20 | 17/20 | 9/20 |

Chosen on validation seeds 20000–20019 (rule: highest success, ties broken by fewer steps):

| n_action_steps | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Success | 17/20 | 15/20 | 18/20 | 18/20 | 14/20 |
| Mean steps to success | 106.6 | 75.0 | 75.7 | 59.8 | 46.6 |

Chosen: **n_action_steps = 10**.

### Final test result

| Setting | Trials | Success | Steps to success |
|---|---|---|---|
| ACT `act_scripted_v1` 30k, n_action_steps 10 | test seeds 10000–10019 (protocol) | **18/20** | |
| same | test seeds 10000–10049 | **47/50 (94%)** | mean 54.1, min 25, max 259 |

95% confidence interval for 47/50 (Wilson): about 84%–98%.

### Failure analysis (checkpoint 30k, n_action_steps 20, test seeds 10000–10019, 11 failures)

All 11 failures were failed grasps: the gripper closed in every trial (gripper state reached 255), and no failure lifted the cube more than 1 cm. Every failure ran into the 300-step timeout instead of ending early.

| Type | Seeds | Evidence |
|---|---|---|
| A: closed beside the cube | 10000, 10005, 10006, 10008, 10010, 10015, 10016, 10017 | closest x-y approach 11–35 mm (successes: mostly ≤ 7 mm; cube width 40 mm) |
| B: aligned, no lift | 10009, 10014, 10018 | closest approach 5.6–7.0 mm, cube lifted only 0.3–1.0 cm |

Several failures were at the edge of the sampling area (x ≈ 0.30–0.31 m or |y| ≥ 0.13 m). Successes were mostly central.

Why the timeout: the scripted demos never contain a missed grasp or a retry, so after a miss the policy is in a situation it never saw (covariate shift).

What helped: executing fewer actions per chunk (more frequent replanning), from 9/20 to 18/20 on the test seeds, with no retraining. With shorter chunks, some successes took much longer (up to 259 steps), which suggests the policy sometimes recovered from a missed first attempt.

### Notes on noise

The same policy and setting (n_action_steps 20) scored 9/20 on the test seeds and 14/20 on the validation seeds. With 20 trials, results move by several trials just from which cube positions were drawn. Differences of about 2 trials are not meaningful.
