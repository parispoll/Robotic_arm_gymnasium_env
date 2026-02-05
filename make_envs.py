from stable_baselines3.common.monitor import Monitor
from fetch_obstacle_env import FetchReachObstacleEnv


def make_fetch_obstacle_env(
    render_mode=None,
    move_obstacle_each_step=False,
    randomize_obstacle=True,
    # Reward params
    goal_dist_scale=1.0,
    step_penalty=0.01,
    collision_penalty=0.0,     # Phase 1 default: off
    near_penalty_scale=0.0,
    near_margin=0.0,
    # Obstacle params
    obstacle_halfsize=(0.08, 0.08, 0.08),
    obstacle_offset=(0.0, 0.05, 0.0),
    max_episode_steps=100,
):
    """
    Returns a thunk for Dummy/SubprocVecEnv.
    Keep all env settings in ONE place to avoid train/eval mismatches.
    """
    def _init():
        env = FetchReachObstacleEnv(
            render_mode=render_mode,
            move_obstacle_each_step=move_obstacle_each_step,
            randomize_obstacle=randomize_obstacle,
            goal_dist_scale=goal_dist_scale,
            step_penalty=step_penalty,
            collision_penalty=collision_penalty,
            near_penalty_scale=near_penalty_scale,
            near_margin=near_margin,
            obstacle_halfsize=obstacle_halfsize,
            obstacle_offset=obstacle_offset,
            max_episode_steps=max_episode_steps,
        )
        return Monitor(env)
    return _init
