import numpy as np


def in_aabb(point_xyz: np.ndarray, center: np.ndarray, halfsize: np.ndarray) -> np.ndarray:
    """
    Vectorized AABB test.
    point_xyz: (..., 3)
    center: (3,)
    halfsize: (3,)
    returns: (...) bool
    """
    delta = np.abs(point_xyz - center)
    return np.all(delta <= (halfsize + 1e-8), axis=-1)


def near_penalty(point_xyz: np.ndarray, center: np.ndarray, halfsize: np.ndarray, margin: float) -> np.ndarray:
    """
    Vectorized distance-to-box outside metric.
    Returns: (...) distance outside the box (0 if inside).
    """
    d = np.abs(point_xyz - center) - halfsize
    outside = np.maximum(d, 0.0)
    return np.linalg.norm(outside, axis=-1)


def compute_reward(
    achieved_goal,
    desired_goal,
    obstacle_center: np.ndarray,
    obstacle_halfsize: np.ndarray,
    goal_dist_scale: float,
    step_penalty: float,
    collision_penalty: float,
    near_penalty_scale: float,
    near_margin: float,
):
    """
    HER-compatible reward. Supports single (3,) and batched (N,3).
    Returns shape: () or (N,)
    """
    ag = np.asarray(achieved_goal, dtype=np.float32)
    dg = np.asarray(desired_goal, dtype=np.float32)

    # goal shaping
    dist = np.linalg.norm(ag - dg, axis=-1)
    r = -goal_dist_scale * dist - step_penalty

    # collision penalty
    collided = in_aabb(ag, obstacle_center.astype(np.float32), obstacle_halfsize.astype(np.float32))
    r = r - collision_penalty * collided.astype(np.float32)

    # optional near penalty (smooth)
    if near_penalty_scale > 0.0 and near_margin > 0.0:
        d_out = near_penalty(ag, obstacle_center.astype(np.float32), obstacle_halfsize.astype(np.float32), near_margin)
        near = np.maximum(near_margin - d_out, 0.0)
        r = r - near_penalty_scale * near

    return r
