import os
import gymnasium_robotics.envs.fetch.reach as reach_mod
from gymnasium_robotics.envs.fetch.reach import MujocoFetchReachEnv

class FetchReachCustomXMLEnv(MujocoFetchReachEnv):
    def __init__(self, render_mode=None, **kwargs):
        this_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(this_dir, "assets", "fetch", "reach_obstacle.xml")

        # Patch module-level constant used by MujocoFetchReachEnv
        reach_mod.MODEL_XML_PATH = model_path

        # IMPORTANT: pass render_mode through so mujoco_renderer uses "human"
        super().__init__(render_mode=render_mode, **kwargs)
