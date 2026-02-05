import gymnasium as gym
import gymnasium_robotics
import numpy as np

def baseline_policy(obs, gain=10.0):
    ag = obs["achieved_goal"]
    dg = obs["desired_goal"]
    delta = dg - ag

    # FetchReach action is 4D: dx, dy, dz, gripper
    action = np.zeros(4, dtype=np.float32)
    action[:3] = gain * delta[:3]
    action[3] = 0.0  # gripper unused for reach

    return np.clip(action, -1.0, 1.0)

def evaluate(env_id="FetchReach-v4", episodes=100):
    env = gym.make(env_id)

    successes = 0
    final_dists = []

    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        last_dist = None

        while not done:
            action = baseline_policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ag = obs["achieved_goal"]
            dg = obs["desired_goal"]
            last_dist = float(np.linalg.norm(ag - dg))

        final_dists.append(last_dist)
        if last_dist < 0.05:
            successes += 1

    env.close()

    print(f"[Baseline] Episodes: {episodes}")
    print(f"[Baseline] Success rate (@ 5 cm): {successes/episodes:.2f}")
    print(f"[Baseline] Mean final distance: {np.mean(final_dists):.4f} m")

if __name__ == "__main__":
    evaluate()
