import matplotlib.pyplot as plt
from interception_env import Interception 
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

env = Interception(
    boundary_size=500,
    capture_radius=20,
    max_steps=5000,
    reward_catch=100,
    reward_target_reached=-100,
    reward_pursuer_out=-50,
    reward_intruder_out=10,
    reward_per_step=-0.01,
    alpha=10,
    beta=2,
    distance_normalizer=150.0,
    velocity_alignment_scale=1
)

env = Monitor(env)
env = DummyVecEnv([lambda: env])

print('Starting training...')
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1
)

model.learn(total_timesteps=1000000, progress_bar=True)
model.save("ppo_interception")

print('\nTesting trained model...')
test_env = Interception()
episodes = 10

for ep in range(episodes):
    obs, _ = test_env.reset()
    terminated = False
    truncated = False
    episode_reward = 0

    while not (terminated or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        print(action)
        episode_reward += reward
        test_env.render()

    print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}", end="")
    if terminated and 'reason' in info:
        print(f" | Outcome: {info['reason']}")
    else:
        print(" | Outcome: timeout")
    
    plt.pause(1)

test_env.close()