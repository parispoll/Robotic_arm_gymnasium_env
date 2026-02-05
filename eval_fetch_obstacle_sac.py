# eval_fetch_obstacle.py
import os
import time
import numpy as np

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from fetch_obstacle_env import FetchReachObstacleEnv


# =========================
# PHASE CONTROL (edit only this)
# =========================
PHASE_NAME = "phase2b_retry"   # "phase1", "phase2a", "phase2b", "phase3"

# If you want to render slower/faster
SLEEP_SEC = 0.01

# How many episodes to evaluate
N_EPISODES = 100

# =========================
# Paths derived from phase
# =========================
LOG_DIR = f"./logs_fetch_obstacle_{PHASE_NAME}"
VECNORM_PATH = os.path.join(LOG_DIR, "vecnormalize.pkl")

BEST_MODEL_PATH = os.path.join(LOG_DIR, "best", "best_model")
FINAL_MODEL_PATH = os.path.join(LOG_DIR, f"sac_her_fetch_obstacle_{PHASE_NAME}")


# =========================
# ENV SETTINGS (must match training phase)
# =========================
# Keep this in sync with train_fetch_obstacle.py for the same PHASE_NAME
ENV_KWARGS = dict(
    render_mode="human",
    move_obstacle_each_step=(PHASE_NAME == "phase3"),
    randomize_obstacle=True,
    goal_dist_scale=2.0,
    step_penalty=0.01,

    collision_penalty=(
        0.0 if PHASE_NAME == "phase1"
        else 2.0 if PHASE_NAME == "phase2a"
        else 5.0 if PHASE_NAME == "phase2b"
        else 10.0
    ),
    near_penalty_scale=(1.0 if PHASE_NAME == "phase3" else 0.0),
    near_margin=(0.05 if PHASE_NAME == "phase3" else 0.0),
)


def make_env():
    def _init():
        return Monitor(FetchReachObstacleEnv(**ENV_KWARGS))
    return _init


def pick_model_path():
    if os.path.exists(BEST_MODEL_PATH + ".zip"):
        return BEST_MODEL_PATH, "BEST"
    if os.path.exists(FINAL_MODEL_PATH + ".zip"):
        return FINAL_MODEL_PATH, "FINAL"
    raise FileNotFoundError(
        f"Could not find model for phase '{PHASE_NAME}'. "
        f"Tried:\n  {BEST_MODEL_PATH}.zip\n  {FINAL_MODEL_PATH}.zip"
    )


def main():
    # 1) Build vec env
    env = DummyVecEnv([make_env()])

    # 2) Load VecNormalize stats for this phase
    if not os.path.exists(VECNORM_PATH):
        raise FileNotFoundError(
            f"Missing VecNormalize stats: {VECNORM_PATH}\n"
            f"Make sure you saved it at the end of training for phase '{PHASE_NAME}'."
        )

    env = VecNormalize.load(VECNORM_PATH, env)
    env.training = False
    env.norm_reward = False

    # 3) Load model (prefer best)
    model_path, which = pick_model_path()
    print(f"Loading {which} model: {model_path}.zip")
    model = SAC.load(model_path, env=env)

    # 4) Rollout + metrics
    ep_rewards = []
    ep_success = []
    ep_collided = []

    obs = env.reset()
    ep_r = 0.0
    ep_hit = False

    while len(ep_rewards) < N_EPISODES:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        env.render()
        time.sleep(SLEEP_SEC)

        ep_r += float(reward[0])

        info0 = infos[0]
        if bool(info0.get("collision", False)):
            ep_hit = True

        if done[0]:
            ep_rewards.append(ep_r)
            ep_r = 0.0

            ep_success.append(float(info0.get("is_success", 0.0)))
            ep_collided.append(1.0 if ep_hit else 0.0)
            ep_hit = False

            obs = env.reset()

    env.close()


    print("\n================ EVAL RESULTS ================")
    print(f"Phase: {PHASE_NAME}")
    print(f"Episodes: {N_EPISODES}")
    print(f"Mean reward: {np.mean(ep_rewards):.3f} +/- {np.std(ep_rewards):.3f}")
    print(f"Success rate: {np.mean(ep_success):.3f}")
    print(f"Episode collision rate: {np.mean(ep_collided):.3f}")
    print("=============================================\n")


if __name__ == "__main__":
    main()
