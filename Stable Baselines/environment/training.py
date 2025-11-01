import matplotlib.pyplot as plt
from interception_env import Interception 
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np

class TestCallback(BaseCallback):
    def __init__(self, test_env, test_freq=50000, n_test_episodes=10, verbose=0):
        super(TestCallback, self).__init__(verbose)
        self.test_env = test_env
        self.test_freq = test_freq
        self.n_test_episodes = n_test_episodes
        self.test_rewards = []
        self.test_timesteps = []
        
    def _on_step(self):
        if self.n_calls % self.test_freq == 0:
            episode_rewards = []
            
            for ep in range(self.n_test_episodes):
                obs, _ = self.test_env.reset()
                terminated = False
                truncated = False
                episode_reward = 0
                
                while not (terminated or truncated):
                    action, _states = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = self.test_env.step(action)
                    episode_reward += reward
                
                episode_rewards.append(episode_reward)
            
            avg_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            self.test_rewards.append(avg_reward)
            self.test_timesteps.append(self.n_calls)
            
            print(f"\n{'='*50}")
            print(f"Testing at timestep {self.n_calls}")
            print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
            print(f"{'='*50}\n")
        
        return True

# Create training environment with better parameters
env = Interception(
    boundary_size=500,
    capture_radius=30,
    max_steps=1000, 
    dt=0.01,     
    max_accel=500,
    max_velocity=20,
    initial_max_velocity=0, 
    reward_catch=100,
    reward_target_reached=-100,
    reward_pursuer_out=-10,
    reward_intruder_out=0,
    reward_per_step=-0.01,
    reward_closer=1,
    reward_further=-1
)

env = Monitor(env)
env = DummyVecEnv([lambda: env])

# Create test environment with same parameters
test_env = Interception(
    boundary_size=500,
    capture_radius=20,
    max_steps=1000,
    dt=0.1,
    max_accel=500,
    max_velocity=100,
    initial_max_velocity=10,
    reward_catch=100,
    reward_target_reached=-100,
    reward_pursuer_out=-10,
    reward_intruder_out=0,
    reward_per_step=-0.01,
    reward_closer=1,
    reward_further=-1
)

# Create callback
test_callback = TestCallback(test_env, test_freq=50000, n_test_episodes=10)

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

model.learn(total_timesteps=1000000, progress_bar=True, callback=test_callback)
model.save("ppo_interception")

# Plot test rewards
plt.figure(figsize=(10, 6))
plt.plot(test_callback.test_timesteps, test_callback.test_rewards, marker='o', linewidth=2, markersize=6)
plt.xlabel('Training Timesteps', fontsize=12)
plt.ylabel('Average Test Reward', fontsize=12)
plt.title('Average Test Reward During Training', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('test_rewards_during_training.png', dpi=300)
plt.show()

print('\nFinal Testing of trained model...')
episodes = 10
final_rewards = []

for ep in range(episodes):
    obs, _ = test_env.reset()
    terminated = False
    truncated = False
    episode_reward = 0

    while not (terminated or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        episode_reward += reward
        test_env.render()

    final_rewards.append(episode_reward)
    print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}", end="")
    if terminated and 'reason' in info:
        print(f" | Outcome: {info['reason']}")
    else:
        print(" | Outcome: timeout")
    
    plt.pause(1)

print(f"\nFinal Average Reward: {np.mean(final_rewards):.2f} ± {np.std(final_rewards):.2f}")

test_env.close()