import matplotlib.pyplot as plt
from interception_env import Interception 
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import json
import pickle
from datetime import datetime

class TrainingMonitorCallback(BaseCallback):
    def __init__(self, test_env, test_freq=50000, n_test_episodes=10, window_size=1000, verbose=0):
        super(TrainingMonitorCallback, self).__init__(verbose)
        self.test_env = test_env
        self.test_freq = test_freq
        self.n_test_episodes = n_test_episodes
        self.test_rewards = []
        self.test_timesteps = []
        
        # For tracking training rewards
        self.window_size = window_size
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.training_avg_rewards = []
        self.training_timesteps = []
        
    def _on_step(self):
        # Track training rewards
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        # Check if episode ended
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            
            # Calculate average over last window_size episodes
            if len(self.episode_rewards) >= self.window_size:
                avg_reward = np.mean(self.episode_rewards[-self.window_size:])
                self.training_avg_rewards.append(avg_reward)
                self.training_timesteps.append(self.n_calls)
                
                if len(self.episode_rewards) % self.window_size == 0:
                    print(f"\nTraining - Episodes {len(self.episode_rewards)-self.window_size+1}-{len(self.episode_rewards)}: Avg Reward = {avg_reward:.2f}")
            
            # Reset episode tracking
            self.current_episode_reward = 0
            self.current_episode_length = 0
        
        # Periodic testing
        if self.n_calls % self.test_freq == 0:
            episode_rewards = []
            outcomes = {'catch': 0, 'target_reached': 0, 'pursuer_out': 0, 'intruder_out': 0, 'timeout': 0}
            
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
                
                # Track outcomes
                if terminated and 'reason' in info:
                    outcomes[info['reason']] += 1
                else:
                    outcomes['timeout'] += 1
            
            avg_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            self.test_rewards.append(avg_reward)
            self.test_timesteps.append(self.n_calls)
            
            print(f"\n{'='*60}")
            print(f"Testing at timestep {self.n_calls} ({len(self.episode_rewards)} training episodes)")
            print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
            print(f"Outcomes: {outcomes}")
            print(f"{'='*60}\n")
        
        return True

# Environment parameters (keep them in a dictionary for easy saving/loading)
env_params = {
    'boundary_size': 500,
    'capture_radius': 10,
    'max_steps': 1000,
    'dt': 0.1,
    'max_accel': 500,
    'max_velocity': 20,
    'initial_max_velocity': 0,
    'reward_catch': 1000,
    'reward_target_reached': -1000,
    'reward_pursuer_out': -10,
    'reward_intruder_out': 0,
    'reward_per_step': -0.1,
    'reward_closer': 1,
    'reward_further': -1,
    'max_intruder_accel': 10
}

# Create training environment
env = Interception(**env_params)
env = Monitor(env)
env = DummyVecEnv([lambda: env])

# Create test environment
test_env = Interception(**env_params)

# Create callback
callback = TrainingMonitorCallback(test_env, test_freq=50000, n_test_episodes=10, window_size=1000)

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

model.learn(total_timesteps=10000000, progress_bar=True, callback=callback)

# Save everything
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_dir = f"trained_model_{timestamp}"

import os
os.makedirs(save_dir, exist_ok=True)

# 1. Save the trained model
model.save(f"{save_dir}/ppo_interception")
print(f"\nModel saved to {save_dir}/ppo_interception.zip")

# 2. Save environment parameters
with open(f"{save_dir}/env_params.json", 'w') as f:
    json.dump(env_params, f, indent=4)
print(f"Environment parameters saved to {save_dir}/env_params.json")

# 3. Save training results
training_results = {
    'training_avg_rewards': callback.training_avg_rewards,
    'training_timesteps': callback.training_timesteps,
    'test_rewards': callback.test_rewards,
    'test_timesteps': callback.test_timesteps,
    'episode_rewards': callback.episode_rewards,
    'episode_lengths': callback.episode_lengths
}
with open(f"{save_dir}/training_results.pkl", 'wb') as f:
    pickle.dump(training_results, f)
print(f"Training results saved to {save_dir}/training_results.pkl")

# 4. Plot and save figures
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

if len(callback.training_avg_rewards) > 0:
    ax1.plot(callback.training_timesteps, callback.training_avg_rewards, linewidth=2, color='blue')
    ax1.set_xlabel('Training Timesteps', fontsize=12)
    ax1.set_ylabel('Average Reward (1000 episodes)', fontsize=12)
    ax1.set_title('Training Performance (Rolling Average)', fontsize=14)
    ax1.grid(True, alpha=0.3)

if len(callback.test_rewards) > 0:
    ax2.plot(callback.test_timesteps, callback.test_rewards, marker='o', linewidth=2, markersize=6, color='green')
    ax2.set_xlabel('Training Timesteps', fontsize=12)
    ax2.set_ylabel('Average Test Reward', fontsize=12)
    ax2.set_title('Test Performance (10 episodes)', fontsize=14)
    ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{save_dir}/training_progress.png', dpi=300)
print(f"Training plot saved to {save_dir}/training_progress.png")
plt.show()

# 5. Save a summary report
summary = {
    'timestamp': timestamp,
    'total_episodes': len(callback.episode_rewards),
    'total_timesteps': 1000000,
    'final_avg_reward': float(callback.training_avg_rewards[-1]) if callback.training_avg_rewards else None,
    'best_test_reward': float(max(callback.test_rewards)) if callback.test_rewards else None,
    'env_params': env_params
}
with open(f"{save_dir}/summary.json", 'w') as f:
    json.dump(summary, f, indent=4)
print(f"Summary saved to {save_dir}/summary.json")

print(f"\n{'='*60}")
print(f"All results saved in directory: {save_dir}")
print(f"{'='*60}\n")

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