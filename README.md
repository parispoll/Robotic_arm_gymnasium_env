# FetchReach Obstacle Avoidance (SAC + HER)

This repository contains a custom **FetchReach** MuJoCo environment with a **visual obstacle**, trained using **SAC + HER (Stable-Baselines3)**.  
The project is structured around **phased training** to progressively learn reaching, avoidance, and safe navigation.

---

## 1) Project Overview

**Goal:**  
Train a Fetch robot arm to reach a target while avoiding a static obstacle.

**Key features:**
- Custom MuJoCo XML with obstacle and target sites
- Gymnasium-compatible environment
- HER-compatible reward function (`compute_reward` supports batched inputs)
- Multi-phase curriculum learning
- Separate scripts for training, evaluation, and visualization

---

## 2) Repository Structure



```text
rl_robot_arm/
│
├── fetch_obstacle_env.py # Main custom Gym environment
├── fetch_reach_custom_xml_env.py # FetchReach with custom XML
│
├── envs/
│ ├── config.py # Environment configuration
│ ├── obstacle_dynamics.py # Obstacle placement logic
│ ├── reward.py # Reward computation (HER-compatible)
│ ├── mujoco_sync.py # MuJoCo visual synchronization
│
├── assets/
│ └── fetch/
│ └── reach_obstacle.xml # Custom MuJoCo XML
│
├── train_fetch_obstacle_sac.py # Training entry point (SAC + HER)
├── eval_fetch_obstacle_sac.py # Evaluation script
├── run_fetch_obstacle_sac.py # Visual simulation (human render)
│
└── logs_fetch_obstacle_* # Training runs (models, vecnormalize, best checkpoints)
```

---

## 3) How the Environment Executes (order of calls)

### Environment creation
When SB3 creates the env (via `DummyVecEnv`), it calls:
1. `FetchReachObstacleEnv.__init__`
2. `FetchReachCustomXMLEnv.__init__` → loads MuJoCo model from custom XML
3. Observation space is built (including obstacle center + halfsize)

### Episode reset flow
On `env.reset()`:
1. MuJoCo base env resets and returns `obs`
2. Read:
   - `ag = obs["achieved_goal"]`
   - `dg = obs["desired_goal"]`
3. Place obstacle:
   - `compute_obstacle_center(ag, dg, ..., min_obstacle_to_goal=...)`
4. Sync visuals:
   - `sync_goal(...)`, `sync_obstacle(...)`
5. Return augmented observation and `info`

### Step flow
On `env.step(action)`:
1. MuJoCo physics steps forward
2. Optional obstacle motion (if enabled)
3. Visual sync
4. Reward + collision logic
5. Return augmented observation and `info`

### HER reward calls
HER calls:
- `env.compute_reward(achieved_goal, desired_goal, info)`  
This must support batched inputs.

---

## 4) Setup and run

Activate your existing Python environment from the repository directory. The repository does not currently provide a dependency lockfile; its scripts require the relevant MuJoCo, Gymnasium, Stable-Baselines3 and robotics dependencies.

```bash
source .venv/bin/activate
python train_fetch_obstacle_sac.py
```

## Recommended workflow

1. Choose phase settings in the training script (`ENV_KWARGS`).
2. Set a unique log folder and train.
3. Evaluate with `eval_fetch_obstacle_sac.py`.
4. Visualize with `run_fetch_obstacle_sac.py`.
5. Commit stable changes.
