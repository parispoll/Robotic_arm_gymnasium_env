import time

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from fetch_obstacle_env import FetchReachObstacleEnv


MODEL_PATH = "ppo_fetchreach_obstacle_v2"


def make_env(render_mode="human"):
    def _init():
        env = FetchReachObstacleEnv(
            render_mode=render_mode,
            move_obstacle_each_step=False,
            randomize_obstacle=True,
        )
        return Monitor(env)
    return _init


def main():
    env = DummyVecEnv([make_env(render_mode="human")])

    model = PPO.load(MODEL_PATH, env=env)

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
