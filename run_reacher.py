import gymnasium as gym
from stable_baselines3 import PPO

def main():
    env = gym.make("Reacher-v5", render_mode="human")
    model = PPO.load("ppo_reacher")

    obs, info = env.reset()
    for _ in range(2000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()

if __name__ == "__main__":
    main()
