import matplotlib.pyplot as plt
from interception_env import Interception 
from pathlib import Path
import numpy as np
import pickle
import torch
import torch.nn as nn
from torch.distributions import Normal
import time

# ============================================================================
# COPY OF ACTOR-CRITIC ARCHITECTURE (needed for loading)
# ============================================================================

class ActorCritic(nn.Module):
    """Enhanced Actor-Critic network: state -> 128 -> 256 -> 128 -> action"""
    def __init__(self, obs_dim, action_dim, hidden_dims=[128, 256, 128], action_scale=1000.0):
        super().__init__()
        
        self.action_scale = action_scale
        
        # Shared feature extractor with LayerNorm
        layers = []
        prev_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        self.feature = nn.Sequential(*layers)
        
        # Actor head (policy)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh()
        )
        
        self.actor_logstd = nn.Parameter(torch.ones(action_dim) * -0.5)
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, obs):
        return self.feature(obs)
    
    def get_action(self, obs, deterministic=False):
        features = self.forward(obs)
        mean = self.actor_mean(features) * self.action_scale
        
        if deterministic:
            return mean, None, None
        
        std = torch.exp(self.actor_logstd).clamp(-20, 2) * self.action_scale
        dist = Normal(mean, std)
        action = dist.sample()
        action = torch.clamp(action, -self.action_scale, self.action_scale)
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, dist.entropy().sum(dim=-1)


# ============================================================================
# DEMONSTRATION FUNCTION
# ============================================================================

def demonstrate_trained_agent(model_dir='single_agent_results-copy', 
                              n_demo_episodes=10, 
                              delay=0.05,
                              show_training_plots=True):
    """
    Load and demonstrate a trained PPO agent.
    
    Args:
        model_dir: Subfolder containing the trained model and stats (e.g., 'single_agent_results')
        n_demo_episodes: Number of episodes to demonstrate
        delay: Time delay between frames for visualization
        show_training_plots: Whether to display training curves first
    """
    # Convert to Path and make sure it's relative to current directory
    model_path = Path(model_dir)
    
    print(f"Looking for models in: {model_path.absolute()}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Directory '{model_dir}' not found in current folder")
    
    # 1. Load training statistics
    print(f"Loading training results from {model_dir}...")
    stats_file = model_path / 'training_stats_single_agent.pkl'
    
    try:
        with open(stats_file, 'rb') as f:
            training_stats = pickle.load(f)
        print(f"✓ Training statistics loaded from {stats_file}")
    except FileNotFoundError:
        print(f"✗ Could not find {stats_file}")
        training_stats = None
    
    # 2. Display training curves
    if show_training_plots and training_stats is not None:
        print("Displaying training results...")
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        test_episodes = np.array(training_stats['episodes'])
        
        # Plot 1: Rewards
        ax = axes[0, 0]
        train_rewards = np.array(training_stats['train_rewards'])
        test_rewards_mean = np.array(training_stats['test_rewards_mean'])
        test_rewards_std = np.array(training_stats['test_rewards_std'])
        
        window = 100
        if len(train_rewards) >= window:
            train_smooth = np.convolve(train_rewards, np.ones(window)/window, mode='valid')
            train_episodes = np.arange(window-1, len(train_rewards))
            ax.plot(train_episodes, train_smooth, color='blue', linewidth=2, label='Training (rolling avg)')
        
        ax.plot(test_episodes, test_rewards_mean, color='red', linewidth=2, marker='o', markersize=4, label='Testing')
        ax.fill_between(test_episodes, test_rewards_mean - test_rewards_std, test_rewards_mean + test_rewards_std,
                         color='red', alpha=0.2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Training Performance')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Capture Rate
        ax = axes[0, 1]
        capture_rates = np.array(training_stats['capture_rates']) * 100
        ax.plot(test_episodes, capture_rates, color='blue', linewidth=2, marker='o', markersize=4)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Capture Rate (%)')
        ax.set_title('Capture Rate Over Time')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        
        # Plot 3: Policy Loss
        ax = axes[0, 2]
        ax.plot(test_episodes, training_stats['policy_loss'], color='blue', linewidth=2, marker='o')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Policy Loss')
        ax.set_title('Policy Loss')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Value Loss
        ax = axes[1, 0]
        ax.plot(test_episodes, training_stats['value_loss'], color='green', linewidth=2, marker='o')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Value Loss')
        ax.set_title('Value Loss')
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Entropy
        ax = axes[1, 1]
        ax.plot(test_episodes, training_stats['entropy'], color='purple', linewidth=2, marker='o')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Entropy')
        ax.set_title('Policy Entropy')
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Episode Outcomes
        ax = axes[1, 2]
        target_rates = np.array(training_stats['target_rates']) * 100
        ax.plot(test_episodes, capture_rates, color='blue', linewidth=2, marker='o', label='Capture Rate')
        ax.plot(test_episodes, target_rates, color='red', linewidth=2, marker='s', label='Target Reached')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Rate (%)')
        ax.set_title('Episode Outcomes')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        
        plt.suptitle('Training Summary', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        print("✓ Training plots displayed")
    
    # 3. Load the trained model
    print(f"\nLoading trained agent from {model_dir}/...")
    obs_dim = 8
    action_dim = 2
    action_scale = 1000.0
    
    policy = ActorCritic(obs_dim, action_dim, action_scale=action_scale)
    
    # Try to load best model, fall back to final model if not available
    best_model_path = model_path / 'best_pursuer_single_agent.pth'
    final_model_path = model_path / 'final_pursuer_single_agent.pth'
    
    if best_model_path.exists():
        policy.load_state_dict(torch.load(best_model_path))
        print(f"✓ Loaded BEST model from {best_model_path}")
        model_type = "BEST"
    elif final_model_path.exists():
        policy.load_state_dict(torch.load(final_model_path))
        print(f"✓ Loaded FINAL model from {final_model_path}")
        model_type = "FINAL"
    else:
        # List what files are actually in the directory
        print(f"\n✗ No model files found in {model_path}")
        print(f"Files in directory:")
        for f in model_path.iterdir():
            print(f"  - {f.name}")
        raise FileNotFoundError(f"No .pth model files found in {model_dir}")
    
    policy.eval()
    
    # 4. Create environment for demonstration
    print("\nCreating demonstration environment...")
    demo_env = Interception(
        boundary_size=300,
        max_steps=2000,
        reward_catch=100,
        reward_target_reached=-100,
        reward_per_step=-0.05,
        reward_closer=5,
        reward_further=-5,
        max_accel=1000,
        reward_pursuer_out=-1000,
        interception_zone_radius=100
    )
    print("✓ Environment created")
    
    # 5. Run demonstration episodes
    print('\n' + '='*80)
    print(f'DEMONSTRATING {model_type} MODEL')
    print(f'Running {n_demo_episodes} episodes with visualization')
    print('='*80)
    
    demo_rewards = []
    outcomes = {'catch': 0, 'target_reached': 0, 'pursuer_out': 0, 'intruder_out': 0, 'timeout': 0}
    
    for ep in range(n_demo_episodes):
        obs, _ = demo_env.reset()
        terminated = False
        truncated = False
        episode_reward = 0
        step_count = 0
        
        print(f"\n--- Episode {ep + 1}/{n_demo_episodes} ---")
        
        while not (terminated or truncated):
            # Get action from policy (deterministic)
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action, _, _ = policy.get_action(obs_tensor, deterministic=True)
                action = action[0].numpy()
            
            obs, reward, terminated, truncated, info = demo_env.step(action)
            episode_reward += reward
            step_count += 1
            
            demo_env.render()
            time.sleep(delay)
            
            # Print progress every 200 steps
            if step_count % 200 == 0:
                dist = np.linalg.norm(demo_env.pursuer_pos - demo_env.intruder_pos)
                print(f"  Step {step_count}: Distance = {dist:.2f}, Reward = {episode_reward:.2f}")
        
        demo_rewards.append(episode_reward)
        
        # Track outcome
        if terminated and 'reason' in info:
            outcomes[info['reason']] += 1
            outcome = info['reason']
        else:
            outcomes['timeout'] += 1
            outcome = 'timeout'
        
        dist_final = np.linalg.norm(demo_env.pursuer_pos - demo_env.intruder_pos)
        print(f"Episode {ep + 1} complete:")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Steps: {step_count}")
        print(f"  Outcome: {outcome}")
        print(f"  Final distance: {dist_final:.2f}")
        
        # Keep window visible briefly between episodes
        time.sleep(1)
        
        # Clear the current plot but don't close the figure
        if hasattr(demo_env, 'ax'):
            demo_env.ax.clear()
    
    # Close environment after all episodes
    demo_env.close()
    
    # 6. Print summary statistics
    print(f"\n{'='*80}")
    print(f"DEMONSTRATION RESULTS ({n_demo_episodes} episodes)")
    print(f"{'='*80}")
    print(f"Model Type: {model_type}")
    print(f"Model Location: {model_path.absolute()}")
    print(f"Average Reward: {np.mean(demo_rewards):.2f} ± {np.std(demo_rewards):.2f}")
    print(f"Min Reward: {np.min(demo_rewards):.2f}")
    print(f"Max Reward: {np.max(demo_rewards):.2f}")
    print(f"\nOutcomes:")
    for outcome, count in outcomes.items():
        percentage = (count / n_demo_episodes) * 100
        print(f"  {outcome:20s}: {count:2d} ({percentage:5.1f}%)")
    print(f"{'='*80}\n")
    
    return demo_rewards, outcomes


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Configuration - UPDATE THIS to match your subfolder name
    MODEL_DIR = 'single_agent_results'  # <-- Change this if your subfolder has a different name
    NUM_EPISODES = 10
    DELAY = 0.05  # Adjust for visualization speed (lower = faster)
    SHOW_PLOTS = True
    
    print("="*80)
    print("TRAINED AGENT DEMONSTRATION")
    print("="*80)
    print(f"Looking for models in subfolder: {MODEL_DIR}")
    print(f"Current directory: {Path.cwd()}")
    print(f"Number of episodes: {NUM_EPISODES}")
    print(f"Visualization delay: {DELAY}s per frame")
    print("="*80)
    
    # Run demonstration
    try:
        rewards, outcomes = demonstrate_trained_agent(
            model_dir=MODEL_DIR,
            n_demo_episodes=NUM_EPISODES,
            delay=DELAY,
            show_training_plots=SHOW_PLOTS
        )
        
        print("\n✓ Demonstration complete!")
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure you've trained a model first")
        print("  2. Check that MODEL_DIR matches your results subfolder name")
        print("  3. Current directory should contain:")
        print(f"     {MODEL_DIR}/")
        print(f"     ├── best_pursuer_single_agent.pth (or final_pursuer_single_agent.pth)")
        print(f"     └── training_stats_single_agent.pkl (optional)")
        print("\n  4. List of subfolders in current directory:")
        for item in Path.cwd().iterdir():
            if item.is_dir():
                print(f"     - {item.name}/")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()