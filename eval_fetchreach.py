import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO

def evaluate(model_path="ppo_fetchreach_v4", env_id="FetchReach-v4", episodes=100):
    env = gym.make(env_id)
    model = PPO.load(model_path)

    successes = 0
    final_dists = []
    steps_list = []

    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        steps = 0
        last_dist = None

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

            ag = obs["achieved_goal"]
            dg = obs["desired_goal"]
            last_dist = float(np.linalg.norm(ag - dg))

        steps_list.append(steps)
        final_dists.append(last_dist)
        if last_dist < 0.05:
            successes += 1

    env.close()

    print(f"Episodes: {episodes}")
    print(f"Success rate (@ 5 cm): {successes/episodes:.2f}")
    print(f"Mean final distance: {np.mean(final_dists):.4f} m")
    print(f"Median final distance: {np.median(final_dists):.4f} m")
    print(f"Mean steps/episode: {np.mean(steps_list):.1f}")

if __name__ == "__main__":
    evaluate()
