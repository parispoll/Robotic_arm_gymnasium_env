import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

def make_env():
    return gym.make("Reacher-v5")

env = DummyVecEnv([make_env])

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    device="cpu",
)

model.learn(total_timesteps=300_000)
model.save("ppo_reacher")

print("Training complete. Model saved as ppo_reacher.zip")
