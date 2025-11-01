import gymnasium as gym
from stable_baselines3 import PPO
import os


models_dir = "models/PPO-2"
logdir = "logs"

if not os.path.exists(models_dir):
    os.makedirs(models_dir)

if not os.path.exists(logdir):
    os.makedirs(logdir)

env = gym.make("LunarLander-v3")
env.reset()

model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=logdir)
TIMESTEPS = 10000

for i in range(30):
    model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, tb_log_name="PPO")
    model.save(f"{models_dir}/{TIMESTEPS*i}")

'''
eval_env = gym.make("LunarLander-v3", render_mode="human")
episodes = 10

for ep in range(episodes):
    obs, _ = eval_env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        eval_env.render()
        obs, reward, terminated, truncated, info = eval_env.step(eval_env.action_space.sample())

    print(ep)
eval_env.close() '''
env.close()