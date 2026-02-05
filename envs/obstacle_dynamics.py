import numpy as np

def compute_obstacle_center(
    ag: np.ndarray,
    dg: np.ndarray,
    obstacle_offset: np.ndarray,
    randomize_obstacle: bool,
    at_reset: bool,
    rng: np.random.Generator,
    min_obstacle_to_goal: float = 0.15,
    max_tries: int = 30,
) -> np.ndarray:
    """
    Place obstacle near the midpoint, but enforce:
      ||obstacle_center - desired_goal|| >= min_obstacle_to_goal
    Only randomizes at reset.
    """
    mid = 0.5 * (ag + dg)

    for _ in range(max_tries):
        offset = obstacle_offset.copy()

        if randomize_obstacle and at_reset:
            offset[1] += float(rng.uniform(0.03, 0.06))
            offset[2] += float(rng.uniform(-0.02, 0.02))

        center = (mid + offset).astype(np.float32)

        if np.linalg.norm(center - dg) >= min_obstacle_to_goal:
            return center

        # If too close, push it away from the goal along the direction from goal->center
        v = center - dg
        n = np.linalg.norm(v)
        if n < 1e-6:
            v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            n = 1.0
        center = (dg + v / n * min_obstacle_to_goal).astype(np.float32)
        return center  # deterministic fallback

    # Absolute fallback: place it above midpoint a bit
    return (mid + np.array([0.0, 0.08, 0.0], dtype=np.float32)).astype(np.float32)
