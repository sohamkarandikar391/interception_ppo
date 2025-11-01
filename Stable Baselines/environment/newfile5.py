import numpy as np
import matplotlib.pyplot as plt
from interception_env import Interception 
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

class RewardCallback(BaseCallback):
    """
    Callback for logging episode rewards and outcomes
    """
    def __init__(self, verbose=0):
        super(RewardCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.outcomes = {"catch": 0, "target_reached": 0, "pursuer_out": 0, 
                        "intruder_out": 0, "timeout": 0}
        
    def _on_step(self) -> bool:
        # Check if episode ended
        if self.locals.get("dones")[0]:
            info = self.locals.get("infos")[0]
            
            # Log outcome
            if "reason" in info:
                self.outcomes[info["reason"]] += 1
            else:
                self.outcomes["timeout"] += 1
                
            # Log reward
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_lengths.append(info["episode"]["l"])
                
                # Print every 10 episodes
                if len(self.episode_rewards) % 10 == 0:
                    recent_rewards = self.episode_rewards[-10:]
                    print(f"\nEpisode {len(self.episode_rewards)}")
                    print(f"  Avg reward (last 10): {np.mean(recent_rewards):.2f}")
                    print(f"  Outcomes: {self.outcomes}")
        
        return True

# Create environment
print("Creating environment...")
env = Interception(
    boundary_size=500,
    capture_radius=15,  # Slightly larger for easier initial learning
    max_steps=5000,  # Shorter episodes initially
    reward_catch=100,
    reward_target_reached=-100,
    reward_pursuer_out=-50,
    reward_intruder_out=10,
    reward_per_step=-0.01,
    # Exponential reward parameters
    alpha=1.0,  # e^(-dist_PI/norm): minimize P-I distance
    beta=0.5,   # e^(-1/dist_IT): keep intruder away from target
    distance_normalizer=100.0,  # Normalize distances (tune based on typical distances)
    velocity_alignment_scale=0.05,
    max_accel=10000
)

# Wrap environment
env = Monitor(env)
env = DummyVecEnv([lambda: env])

# Create callback
callback = RewardCallback()

# Create PPO model with better hyperparameters
print("\nCreating PPO model...")
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=2048,  # Number of steps to collect before update
    batch_size=64,
    n_epochs=10,
    gamma=0.99,  # Discount factor
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,  # Encourage exploration
    verbose=1,
    tensorboard_log="./ppo_interception_tensorboard/"
)

# Train the model
print("\nStarting training...")
print("This will take a while. Monitor the outcomes to see if pursuer is catching intruder.")
model.learn(total_timesteps=500000, callback=callback, progress_bar=True)

print("\nTraining complete!")
model.save("ppo_interception_trained")

# Plot training progress
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(callback.episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training Progress")
plt.grid(True)

plt.subplot(1, 2, 2)
outcomes = callback.outcomes
plt.bar(outcomes.keys(), outcomes.values())
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.title("Episode Outcomes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("training_results.png")
plt.show()

# Test the trained model with visualization
print("\n" + "="*50)
print("Testing trained model with visualization...")
print("="*50)

# Create a new environment for testing
test_env = Interception()
test_episodes = 5

for ep in range(test_episodes):
    obs, _ = test_env.reset()
    terminated = False
    truncated = False
    episode_reward = 0
    step_count = 0

    print(f"\nEpisode {ep + 1}:")
    
    while not (terminated or truncated):
        # Render the environment
        test_env.render()
        
        # Use the trained model to predict actions
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        episode_reward += reward
        step_count += 1

    print(f"  Steps: {step_count}")
    print(f"  Total Reward: {episode_reward:.2f}")
    if terminated and 'reason' in info:
        print(f"  Outcome: {info['reason']}")
    else:
        print(f"  Outcome: timeout")
    
    # Pause between episodes
    plt.pause(2)

test_env.close()
print("\nDone!")