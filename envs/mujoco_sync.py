from dataclasses import dataclass
import numpy as np


@dataclass
class MujocoIds:
    obstacle_body_id: int = -1
    obstacle_geom_id: int = -1
    obstacle_site_id: int = -1
    target_site_id: int = -1
    cached: bool = False


def cache_ids(model) -> MujocoIds:
    import mujoco

    ids = MujocoIds()
    ids.obstacle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")
    ids.obstacle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle0")
    ids.obstacle_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "obstacle_site")
    ids.target_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target0")
    ids.cached = True

    print(
        "Cached IDs:",
        "body(obstacle_body)=", ids.obstacle_body_id,
        "geom_id=", ids.obstacle_geom_id,
        "site_id=", ids.obstacle_site_id,
        "target_site_id=", ids.target_site_id,
    )
    return ids


def sync_obstacle(model, data, ids: MujocoIds, center: np.ndarray, half: np.ndarray):
    import mujoco

    center = center.astype(np.float32)
    half = half.astype(np.float32)

    # Move body (safe with Fetch mocap controller)
    if ids.obstacle_body_id != -1:
        model.body_pos[ids.obstacle_body_id] = center

    # Size + colors
    if ids.obstacle_geom_id != -1:
        model.geom_size[ids.obstacle_geom_id] = half
        model.geom_rgba[ids.obstacle_geom_id] = np.array([1, 0, 1, 1], dtype=np.float32)

    if ids.obstacle_site_id != -1:
        model.site_size[ids.obstacle_site_id] = half
        model.site_rgba[ids.obstacle_site_id] = np.array([1, 0, 0, 1], dtype=np.float32)

    mujoco.mj_forward(model, data)


def sync_goal(model, data, ids: MujocoIds, desired_goal: np.ndarray):
    import mujoco

    if ids.target_site_id != -1:
        model.site_pos[ids.target_site_id] = desired_goal.astype(np.float32)
        model.site_size[ids.target_site_id] = np.array([0.06, 0.06, 0.06], dtype=np.float32)
        model.site_rgba[ids.target_site_id] = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

    mujoco.mj_forward(model, data)
