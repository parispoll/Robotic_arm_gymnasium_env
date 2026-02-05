import gymnasium as gym
import gymnasium_robotics  # registers Fetch envs
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

def make_env():
    env = gym.make("FetchReach-v4")
    return Monitor(env)

env = DummyVecEnv([make_env])

model = PPO(
    "MultiInputPolicy",   # Fetch uses Dict observations
    env,
    verbose=1,
    n_steps=2048,
    batch_size=64,
    gamma=0.98,
    device="cpu",
)

model.learn(total_timesteps=1_000_000)
model.save("ppo_fetchreach_v4")
print("Saved: ppo_fetchreach_v4.zip")
