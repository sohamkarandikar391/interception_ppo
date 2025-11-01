import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")

env.reset()

model = PPO("MlpPolicy", env, verbose=1)
print('starting training')
model.learn(total_timesteps=100000)
eval_env = gym.make("LunarLander-v3", render_mode="human")
episodes = 10
print(episodes)
for ep in range(episodes):
    obs, _ = eval_env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        eval_env.render()
        obs, reward, terminated, truncated, info = eval_env.step(eval_env.action_space.sample())

    print(ep)
eval_env.close()
env.close()