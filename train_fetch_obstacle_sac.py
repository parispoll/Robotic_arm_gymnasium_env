import os

from stable_baselines3 import SAC
from stable_baselines3.her import HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from fetch_obstacle_env import FetchReachObstacleEnv


# =========================
# PHASE CONTROL (edit only these)
# =========================
PHASE_NAME = "phase2b_retry"   # "phase1", "phase2a", "phase2b", "phase3"

# If you want to initialize from a previous run, set LOAD_FROM to a model path (without .zip)
# Examples:
#   "./logs_fetch_obstacle_phase1/best/best_model"
#   "./logs_fetch_obstacle_phase1/sac_her_fetch_obstacle_phase1"
LOAD_FROM = "./logs_fetch_obstacle_phase2a/best/best_model" if PHASE_NAME != "phase1" else None

# How long to train THIS phase
TOTAL_TIMESTEPS = 400_000 if PHASE_NAME != "phase1" else 1_000_000

# Environment params for THIS phase
ENV_KWARGS = dict(
    render_mode=None,
    move_obstacle_each_step=False,  # set True only in phase3/hard mode
    randomize_obstacle=True,
    goal_dist_scale=1.0,
    step_penalty=0.01,

    # ---- penalties (set per phase) ----
    collision_penalty=5.0 if PHASE_NAME == "phase1" else (2.0 if PHASE_NAME == "phase2a" else (5.0 if PHASE_NAME == "phase2b" else 10.0)),
    near_penalty_scale=0.3,   # keep 0 until you want smooth avoidance shaping
    near_margin=0.06,
)

# Optional: Phase 3 example (dynamic obstacle). If you want this, just uncomment:
# if PHASE_NAME == "phase3":
#     ENV_KWARGS["move_obstacle_each_step"] = True
#     ENV_KWARGS["collision_penalty"] = 10.0
#     ENV_KWARGS["near_penalty_scale"] = 1.0
#     ENV_KWARGS["near_margin"] = 0.05


# =========================
# DO NOT EDIT BELOW (core training code)
# =========================
LOG_DIR = f"./logs_fetch_obstacle_{PHASE_NAME}"
os.makedirs(LOG_DIR, exist_ok=True)

N_ENVS = 8


def make_env():
    def _init():
        return Monitor(FetchReachObstacleEnv(**ENV_KWARGS))
    return _init


train_env = DummyVecEnv([make_env() for _ in range(N_ENVS)])
train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

eval_env = DummyVecEnv([make_env()])
eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
eval_env.training = False
eval_env.norm_reward = False

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=os.path.join(LOG_DIR, "best"),
    log_path=LOG_DIR,
    eval_freq=20_000,
    n_eval_episodes=20,
    deterministic=True,
    render=False,
)

# Create model (or load)
if LOAD_FROM is None:
    model = SAC(
        "MultiInputPolicy",
        train_env,
        verbose=1,
        device="cpu",
        buffer_size=1_000_000,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.98,
        tau=0.05,
        train_freq=1,
        gradient_steps=1,
        learning_starts=2000,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=4,
            goal_selection_strategy="future",
        ),
    )
else:
    print(f"Loading model from: {LOAD_FROM}.zip")
    model = SAC.load(LOAD_FROM, env=train_env)

    # keep HER buffer settings consistent when continuing training
    # (SB3 restores them from the checkpoint, so usually no change needed)

print(f"Training {PHASE_NAME} for {TOTAL_TIMESTEPS} timesteps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)

# Save model + vecnormalize for this phase
model.save(os.path.join(LOG_DIR, f"sac_her_fetch_obstacle_{PHASE_NAME}"))
train_env.save(os.path.join(LOG_DIR, "vecnormalize.pkl"))

print(f"Saved model: {LOG_DIR}/sac_her_fetch_obstacle_{PHASE_NAME}.zip")
print(f"Saved vecnorm: {LOG_DIR}/vecnormalize.pkl")
