import time

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from fetch_obstacle_env import FetchReachObstacleEnv


LOG_DIR = "./logs_fetch_obstacle_phase2a"
MODEL_PATH = f"{LOG_DIR}/sac_her_fetch_obstacle_phase2a.zip"
VECNORM_PATH = f"{LOG_DIR}/vecnormalize.pkl"


def make_env(render_mode="human"):
    def _init():
        env = FetchReachObstacleEnv(
            render_mode=render_mode,
            move_obstacle_each_step=False,
            randomize_obstacle=True,
            goal_dist_scale=1.0,
            step_penalty=0.01,
            collision_penalty=0.0,
            near_penalty_scale=0.0,
            near_margin=0.0,
        )
        return Monitor(env)
    return _init


def main():
    # 1. Create vectorized env
    env = DummyVecEnv([make_env(render_mode="human")])

    # 2. Load VecNormalize statistics from training
    env = VecNormalize.load(VECNORM_PATH, env)
    env.training = False
    env.norm_reward = False

    # 3. Load trained SAC model
    model = SAC.load(MODEL_PATH, env=env)

    # 4. Run policy
    obs = env.reset()
    for _ in range(5000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        env.render()

        if done:
            obs = env.reset()

        time.sleep(0.01)


if __name__ == "__main__":
    main()
