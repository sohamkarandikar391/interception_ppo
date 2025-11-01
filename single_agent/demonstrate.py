import matplotlib.pyplot as plt
from interception_env import Interception 
from stable_baselines3 import PPO
import numpy as np
import json
import pickle

# Load the trained model and parameters
model_dir = "trained_model_20251021_155222"  # Replace with your actual directory name

# 1. Load environment parameters
with open(f"{model_dir}/env_params.json", 'r') as f:
    env_params = json.load(f)

# 2. Load the trained model
model = PPO.load(f"{model_dir}/ppo_interception")
print(f"Model loaded from {model_dir}")

# 3. Load and display training results
with open(f"{model_dir}/training_results.pkl", 'rb') as f:
    training_results = pickle.load(f)

# Display training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

if len(training_results['training_avg_rewards']) > 0:
    ax1.plot(training_results['training_timesteps'], training_results['training_avg_rewards'], 
             linewidth=2, color='blue')
    ax1.set_xlabel('Training Timesteps', fontsize=12)
    ax1.set_ylabel('Average Reward (1000 episodes)', fontsize=12)
    ax1.set_title('Training Performance (Rolling Average)', fontsize=14)
    ax1.grid(True, alpha=0.3)

if len(training_results['test_rewards']) > 0:
    ax2.plot(training_results['test_timesteps'], training_results['test_rewards'], 
             marker='o', linewidth=2, markersize=6, color='green')
    ax2.set_xlabel('Training Timesteps', fontsize=12)
    ax2.set_ylabel('Average Test Reward', fontsize=12)
    ax2.set_title('Test Performance (10 episodes)', fontsize=14)
    ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 4. Create environment for demonstration
demo_env = Interception(**env_params)

# 5. Run demonstration episodes
print('\nRunning demonstration episodes...')
n_demo_episodes = 10
demo_rewards = []
outcomes = {'catch': 0, 'target_reached': 0, 'pursuer_out': 0, 'intruder_out': 0, 'timeout': 0}

for ep in range(n_demo_episodes):
    obs, _ = demo_env.reset()
    terminated = False
    truncated = False
    episode_reward = 0
    step_count = 0

    while not (terminated or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = demo_env.step(action)
        episode_reward += reward
        step_count += 1
        demo_env.render()

    demo_rewards.append(episode_reward)
    
    # Track outcome
    if terminated and 'reason' in info:
        outcomes[info['reason']] += 1
        outcome = info['reason']
    else:
        outcomes['timeout'] += 1
        outcome = 'timeout'
    
    print(f"Episode {ep + 1}: Reward = {episode_reward:.2f} | Steps = {step_count} | Outcome: {outcome}")
    
    plt.pause(1)

print(f"\n{'='*60}")
print(f"Demonstration Results:")
print(f"Average Reward: {np.mean(demo_rewards):.2f} ± {np.std(demo_rewards):.2f}")
print(f"Outcomes: {outcomes}")
print(f"{'='*60}\n")

demo_env.close()