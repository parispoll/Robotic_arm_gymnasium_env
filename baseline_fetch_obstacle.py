import numpy as np
from fetch_obstacle_env import FetchReachObstacleEnv

def baseline_policy(obs, gain=10.0):
    ag = obs["achieved_goal"]
    dg = obs["desired_goal"]
    delta = dg - ag
    action = np.zeros(4, dtype=np.float32)
    action[:3] = gain * delta[:3]
    action[3] = 0.0
    return np.clip(action, -1.0, 1.0)

def evaluate(episodes=200, success_threshold=0.05):
    env = FetchReachObstacleEnv()

    successes = 0
    collisions = 0
    final_dists = []

    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        last_dist = None
        collided = False

        while not done:
            action = baseline_policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ag = obs["achieved_goal"]
            dg = obs["desired_goal"]
            last_dist = float(np.linalg.norm(ag - dg))
            collided = collided or bool(info.get("collision", False))

        final_dists.append(last_dist)
        if collided:
            collisions += 1
        if (last_dist is not None) and (last_dist < success_threshold) and (not collided):
            successes += 1

    env.close()
    print(f"[Baseline] Episodes: {episodes}")
    print(f"[Baseline] Success rate (no collision, <{success_threshold:.2f}m): {successes/episodes:.2f}")
    print(f"[Baseline] Collision rate: {collisions/episodes:.2f}")
    print(f"[Baseline] Mean final distance: {np.mean(final_dists):.4f} m")

if __name__ == "__main__":
    evaluate()
