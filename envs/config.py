from dataclasses import dataclass
from typing import Tuple


@dataclass
class FetchObstacleConfig:
    obstacle_halfsize: Tuple[float, float, float] = (0.08, 0.08, 0.08)
    collision_penalty: float = 10.0
    near_penalty_scale: float = 0.0
    near_margin: float = 0.0
    goal_dist_scale: float = 5.0
    step_penalty: float = 0.01

    randomize_obstacle: bool = True
    move_obstacle_each_step: bool = False
    obstacle_offset: Tuple[float, float, float] = (0.0, 0.05, 0.0)

    max_episode_steps: int = 100
