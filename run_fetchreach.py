import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO

def main():
    env = gym.make("FetchReach-v4", render_mode="human")
    model = PPO.load("ppo_fetchreach_v4")

    obs, info = env.reset()
    for _ in range(3000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()

if __name__ == "__main__":
    main()
