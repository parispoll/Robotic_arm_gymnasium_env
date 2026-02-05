import gymnasium as gym
import gymnasium_robotics  # registers Fetch envs
import numpy as np
from gymnasium.wrappers import TimeLimit

from fetch_reach_custom_xml_env import FetchReachCustomXMLEnv
from envs.config import FetchObstacleConfig
from envs.obstacle_dynamics import compute_obstacle_center
from envs.reward import compute_reward as compute_reward_impl
from envs.mujoco_sync import cache_ids, sync_goal, sync_obstacle, MujocoIds


class FetchReachObstacleEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        render_mode=None,
        obstacle_halfsize=(0.08, 0.08, 0.08),
        collision_penalty=10.0,
        near_penalty_scale=0.0,
        near_margin=0.0,
        goal_dist_scale=5.0,
        step_penalty=0.01,
        max_episode_steps=100,
        randomize_obstacle=True,
        move_obstacle_each_step=False,
        obstacle_offset=(0.0, 0.05, 0.0),
        min_obstacle_to_goal=0.15
    ):
        super().__init__()

        self.cfg = FetchObstacleConfig(
            obstacle_halfsize=obstacle_halfsize,
            collision_penalty=collision_penalty,
            near_penalty_scale=near_penalty_scale,
            near_margin=near_margin,
            goal_dist_scale=goal_dist_scale,
            step_penalty=step_penalty,
            max_episode_steps=max_episode_steps,
            randomize_obstacle=randomize_obstacle,
            move_obstacle_each_step=move_obstacle_each_step,
            obstacle_offset=obstacle_offset,
        )

        base_env = FetchReachCustomXMLEnv(render_mode=render_mode)
        self.env = TimeLimit(base_env, max_episode_steps=self.cfg.max_episode_steps)

        self.min_obstacle_to_goal = float(min_obstacle_to_goal)

        self.obstacle_halfsize = np.array(self.cfg.obstacle_halfsize, dtype=np.float32)
        self.obstacle_offset = np.array(self.cfg.obstacle_offset, dtype=np.float32)
        self.obstacle_center = np.zeros(3, dtype=np.float32)



        self.action_space = self.env.action_space

        # Augment observation: append obstacle_center (3) + obstacle_halfsize (3)
        orig = self.env.observation_space
        obs_space = orig["observation"]

        low = np.concatenate([obs_space.low.astype(np.float32), np.full(6, -np.inf, dtype=np.float32)]).astype(np.float32)
        high = np.concatenate([obs_space.high.astype(np.float32), np.full(6, np.inf, dtype=np.float32)]).astype(np.float32)

        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(low=low, high=high, dtype=np.float32),
                "achieved_goal": orig["achieved_goal"],
                "desired_goal": orig["desired_goal"],
            }
        )

        self._ids: MujocoIds = MujocoIds()

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)

        ag = obs["achieved_goal"].astype(np.float32)
        dg = obs["desired_goal"].astype(np.float32)

        # compute obstacle placement (episode-level)
        self.obstacle_center = compute_obstacle_center(
            ag=ag,
            dg=dg,
            obstacle_offset=self.obstacle_offset,
            randomize_obstacle=self.cfg.randomize_obstacle,
            at_reset=True,
            rng=self.np_random,
            min_obstacle_to_goal=self.min_obstacle_to_goal,
        )

        self._sync_visuals(dg)

        obs = self._augment_obs(obs)
        info = dict(info)
        info["obstacle_center"] = self.obstacle_center.copy()
        info["obstacle_halfsize"] = self.obstacle_halfsize.copy()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        ag = obs["achieved_goal"].astype(np.float32)
        dg = obs["desired_goal"].astype(np.float32)

        if self.cfg.move_obstacle_each_step:
            self.obstacle_center = compute_obstacle_center(
                ag=ag,
                dg=dg,
                obstacle_offset=self.obstacle_offset,
                randomize_obstacle=False,   # important: don't jitter every step by default
                at_reset=False,
                rng=self.np_random,
                min_obstacle_to_goal=self.min_obstacle_to_goal,
            )

        self._sync_visuals(dg)

        # SINGLE source of truth for reward (matches HER)
        reward = float(self.compute_reward(ag, dg, info))

        obs = self._augment_obs(obs)
        info = dict(info)
        info["obstacle_center"] = self.obstacle_center.copy()
        info["obstacle_halfsize"] = self.obstacle_halfsize.copy()
        return obs, reward, terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        # NOTE: uses self.obstacle_center; correct as long as obstacle is fixed within episode
        return compute_reward_impl(
            achieved_goal=achieved_goal,
            desired_goal=desired_goal,
            obstacle_center=self.obstacle_center,
            obstacle_halfsize=self.obstacle_halfsize,
            goal_dist_scale=self.cfg.goal_dist_scale,
            step_penalty=self.cfg.step_penalty,
            collision_penalty=self.cfg.collision_penalty,
            near_penalty_scale=self.cfg.near_penalty_scale,
            near_margin=self.cfg.near_margin,
        )

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def _augment_obs(self, obs):
        extra = np.concatenate([self.obstacle_center, self.obstacle_halfsize]).astype(np.float32)
        new_obs = dict(obs)
        new_obs["observation"] = np.concatenate([obs["observation"].astype(np.float32), extra]).astype(np.float32)
        return new_obs

    def _ensure_ids(self):
        if self._ids.cached:
            return
        base = self.env.unwrapped
        self._ids = cache_ids(base.model)

    def _sync_visuals(self, desired_goal: np.ndarray):
        base = self.env.unwrapped
        self._ensure_ids()
        try:
            sync_goal(base.model, base.data, self._ids, desired_goal)
            sync_obstacle(base.model, base.data, self._ids, self.obstacle_center, self.obstacle_halfsize)
        except Exception as e:
            print("SYNC ERROR:", repr(e))
