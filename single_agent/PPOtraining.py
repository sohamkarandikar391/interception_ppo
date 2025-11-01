import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from collections import deque
import os
from pathlib import Path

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
        
        # Actor head (policy) - output gets scaled to action space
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
        
        # Initialize log std to encourage less exploration initially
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
    
    def get_value(self, obs):
        features = self.forward(obs)
        return self.critic(features).squeeze(-1)
    
    def evaluate_actions(self, obs, actions):
        features = self.forward(obs)
        mean = self.actor_mean(features) * self.action_scale
        std = torch.exp(self.actor_logstd).clamp(-20, 2) * self.action_scale
        dist = Normal(mean, std)
        
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(features).squeeze(-1)
        
        return log_prob, entropy, value


class PPOAgent:
    """PPO agent with comprehensive diagnostics"""
    def __init__(self, obs_dim, action_dim, action_scale=1000.0,
                 lr=3e-4, gamma=0.99, gae_lambda=0.95, 
                 clip_epsilon=0.2, epochs=10, batch_size=64,
                 entropy_coef=0.001, value_coef=0.5, max_grad_norm=0.5):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.reward_scale = 0.01 
        self.policy = ActorCritic(obs_dim, action_dim, action_scale=action_scale)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.buffer = {
            'obs': [], 'actions': [], 'rewards': [], 'values': [],
            'log_probs': [], 'dones': []
        }
    
    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / (self.obs_std + 1e-8)
    
    def update_obs_stats(self, obs):
        self.obs_count += 1
        delta = obs - self.obs_mean
        self.obs_mean += delta / self.obs_count
        self.obs_std = np.sqrt(((self.obs_count - 1) * self.obs_std**2 + delta * (obs - self.obs_mean)) / self.obs_count)
    

    def select_action(self, obs, deterministic=False):
        self.update_obs_stats(obs)
        # Normalize observation
        obs_norm = self.normalize_obs(obs)
        
        obs_tensor = torch.FloatTensor(obs_norm).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, _ = self.policy.get_action(obs_tensor, deterministic)
            value = self.policy.get_value(obs_tensor)
        
        return action[0].numpy(), log_prob.item() if log_prob is not None else None, value.item()
    
    def store_transition(self, obs, action, reward, value, log_prob, done):
        scaled_reward = reward * self.reward_scale
        self.buffer['rewards'].append(scaled_reward)
        self.buffer['obs'].append(obs)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['values'].append(value)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['dones'].append(done)
    
    def compute_gae(self, next_value):
        if len(self.buffer['rewards']) == 0:
            return np.array([]), np.array([])
            
        rewards = np.array(self.buffer['rewards'])
        values = np.array(self.buffer['values'] + [next_value])
        dones = np.array(self.buffer['dones'])
        
        advantages = np.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        
        returns = advantages + values[:-1]
        return advantages, returns
    
    def update(self, next_obs):
        if len(self.buffer['obs']) == 0:
            return {}
        
        next_value = self.policy.get_value(
            torch.FloatTensor(next_obs).unsqueeze(0)
        ).item()
        advantages, returns = self.compute_gae(next_value)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        obs = torch.FloatTensor(np.array(self.buffer['obs']))
        actions = torch.FloatTensor(np.array(self.buffer['actions']))
        old_log_probs = torch.FloatTensor(np.array(self.buffer['log_probs']))
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)
        
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_clip_fraction = 0
        updates = 0
        
        for _ in range(self.epochs):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_obs = obs[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                log_probs, entropy, values = self.policy.evaluate_actions(batch_obs, batch_actions)
                
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()
                
                value_loss = 0.5 * (batch_returns - values).pow(2).mean()
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_clip_fraction += clip_fraction.item()
                updates += 1
        
        for key in self.buffer:
            self.buffer[key] = []
        
        return {
            'loss': total_loss / updates,
            'policy_loss': total_policy_loss / updates,
            'value_loss': total_value_loss / updates,
            'entropy': total_entropy / updates,
            'clip_fraction': total_clip_fraction / updates
        }


# ============================================================================
# TESTING FUNCTION
# ============================================================================

def test_agent(env, agent, num_test_episodes=20):
    """Test agent with deterministic policy"""
    test_rewards = []
    test_capture_count = 0
    test_target_reached_count = 0
    test_timeout_count = 0
    test_pursuer_out_count = 0
    
    for _ in range(num_test_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _, _ = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            done = terminated or truncated
        
        test_rewards.append(episode_reward)
        
        if 'reason' in info:
            if info['reason'] == 'catch':
                test_capture_count += 1
            elif info['reason'] == 'target_reached':
                test_target_reached_count += 1
            elif info['reason'] == 'pursuer_out':
                test_pursuer_out_count += 1
        else:
            test_timeout_count += 1
    
    return {
        'mean': np.mean(test_rewards),
        'std': np.std(test_rewards),
        'capture_rate': test_capture_count / num_test_episodes,
        'target_rate': test_target_reached_count / num_test_episodes,
        'timeout_rate': test_timeout_count / num_test_episodes,
        'pursuer_out_rate': test_pursuer_out_count / num_test_episodes,
    }


# ============================================================================
# SINGLE-AGENT TRAINING LOOP
# ============================================================================

def train_single_agent(env, num_episodes=5000, test_interval=100, num_test_episodes=20, save_dir='single_agent_results'):
    """
    Train pursuer agent against scripted intruder.
    This tests if the PPO implementation can solve the basic task.
    All outputs saved to save_dir subfolder.
    """
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    print(f"Saving results to: {save_path.absolute()}\n")
    
    obs_dim = 8
    action_dim = 2
    
    agent = PPOAgent(
        obs_dim, action_dim, 
        action_scale=1000.0, 
        lr=1e-4,  # Reduce learning rate
        entropy_coef=0.01,  # Increase entropy to encourage more exploration
        clip_epsilon=0.2,
        epochs=5,  # Reduce epochs per update
    )
    
    training_stats = {
        'episodes': [],
        'train_rewards': [],
        'test_rewards_mean': [],
        'test_rewards_std': [],
        'capture_rates': [],
        'target_rates': [],
        'policy_loss': [],
        'value_loss': [],
        'entropy': [],
        'clip_fraction': [],
    }
    
    capture_history = deque(maxlen=100)
    best_capture_rate = 0.0
    
    print("=" * 80)
    print("SINGLE-AGENT PPO TRAINING (Pursuer vs Scripted Intruder)")
    print("=" * 80)
    print(f"Training for {num_episodes} episodes")
    print(f"Network: 128 -> 256 -> 128 with LayerNorm")
    print(f"Testing every {test_interval} episodes with {num_test_episodes} test episodes")
    print("=" * 80)
    print("\nStarting training...\n")
    
    for episode in range(num_episodes):
        print(f"\rEpisode {episode + 1}/{num_episodes} ", end='', flush=True)
        
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            done = terminated or truncated
            
            agent.store_transition(obs, action, reward, value, log_prob, done)
            
            obs = next_obs
            episode_reward += reward
        
        update_stats = agent.update(next_obs)
        
        training_stats['train_rewards'].append(episode_reward)
        
        if 'reason' in info:
            capture_history.append(1 if info['reason'] == 'catch' else 0)
        else:
            capture_history.append(0)
        
        if (episode + 1) % test_interval == 0:
            test_results = test_agent(env, agent, num_test_episodes)
            
            training_stats['episodes'].append(episode + 1)
            training_stats['test_rewards_mean'].append(test_results['mean'])
            training_stats['test_rewards_std'].append(test_results['std'])
            training_stats['capture_rates'].append(test_results['capture_rate'])
            training_stats['target_rates'].append(test_results['target_rate'])
            training_stats['policy_loss'].append(update_stats.get('policy_loss', 0))
            training_stats['value_loss'].append(update_stats.get('value_loss', 0))
            training_stats['entropy'].append(update_stats.get('entropy', 0))
            training_stats['clip_fraction'].append(update_stats.get('clip_fraction', 0))
            
            avg_train_reward = np.mean(training_stats['train_rewards'][-test_interval:])
            capture_rate_train = np.mean(capture_history) * 100
            
            print(f"\n{'='*80}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*80}")
            print(f"TRAINING (last {test_interval} episodes):")
            print(f"  Average Reward: {avg_train_reward:.2f}")
            print(f"  Capture Rate: {capture_rate_train:.1f}%")
            print(f"\nTESTING ({num_test_episodes} episodes, deterministic):")
            print(f"  Reward: {test_results['mean']:.2f} ± {test_results['std']:.2f}")
            print(f"  Capture Rate: {test_results['capture_rate']*100:.1f}%")
            print(f"  Target Reached Rate: {test_results['target_rate']*100:.1f}%")
            print(f"  Timeout Rate: {test_results['timeout_rate']*100:.1f}%")
            print(f"  Pursuer Out Rate: {test_results['pursuer_out_rate']*100:.1f}%")
            print(f"\nDIAGNOSTICS:")
            print(f"  Policy Loss: {update_stats.get('policy_loss', 0):.4f}")
            print(f"  Value Loss: {update_stats.get('value_loss', 0):.4f}")
            print(f"  Entropy: {update_stats.get('entropy', 0):.4f}")
            print(f"  Clip Fraction: {update_stats.get('clip_fraction', 0):.4f}")
            print("-" * 80)
            
            if test_results['capture_rate'] > best_capture_rate:
                best_capture_rate = test_results['capture_rate']
                torch.save(agent.policy.state_dict(), save_path / 'best_pursuer_single_agent.pth')
                print(f"  *** New best capture rate: {best_capture_rate*100:.1f}% - Model saved! ***")
            
            if (episode + 1) % 500 == 0:
                torch.save(agent.policy.state_dict(), save_path / f'pursuer_single_ep{episode+1}.pth')
                print(f"  Checkpoint saved at episode {episode+1}")
    
    torch.save(agent.policy.state_dict(), save_path / 'final_pursuer_single_agent.pth')
    
    import pickle
    with open(save_path / 'training_stats_single_agent.pkl', 'wb') as f:
        pickle.dump(training_stats, f)
    print(f"\nFinal model and training stats saved to {save_path}!")
    
    return agent, training_stats


# ============================================================================
# VISUALIZATION - SEPARATE PLOTS
# ============================================================================

def plot_single_agent_results(training_stats, window=100, save_dir='single_agent_results'):
    """Create separate plots for each metric"""
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    train_episodes = np.arange(len(training_stats['train_rewards']))
    test_episodes = np.array(training_stats['episodes'])
    
    train_rewards = np.array(training_stats['train_rewards'])
    test_rewards_mean = np.array(training_stats['test_rewards_mean'])
    test_rewards_std = np.array(training_stats['test_rewards_std'])
    
    def rolling_average(data, window):
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    train_smooth = rolling_average(train_rewards, window)
    train_smooth_episodes = train_episodes[window-1:] if len(train_rewards) >= window else train_episodes
    
    # Plot 1: Rewards
    plt.figure(figsize=(12, 6))
    plt.plot(train_episodes, train_rewards, alpha=0.2, color='blue', linewidth=0.5, label='Training (raw)')
    plt.plot(train_smooth_episodes, train_smooth, color='blue', linewidth=2.5, label=f'Training (rolling avg {window})')
    plt.plot(test_episodes, test_rewards_mean, color='red', linewidth=2.5, marker='o', markersize=4, label='Testing (mean)')
    plt.fill_between(test_episodes, test_rewards_mean - test_rewards_std, test_rewards_mean + test_rewards_std,
                      color='red', alpha=0.2, label='Testing (±1 std)')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('Pursuer Rewards (vs Scripted Intruder)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / 'rewards.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Policy Loss
    plt.figure(figsize=(10, 6))
    plt.plot(test_episodes, training_stats['policy_loss'], color='blue', linewidth=2.5, marker='o')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Policy Loss', fontsize=12)
    plt.title('Policy Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / 'policy_loss.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Value Loss
    plt.figure(figsize=(10, 6))
    plt.plot(test_episodes, training_stats['value_loss'], color='green', linewidth=2.5, marker='o')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Value Loss', fontsize=12)
    plt.title('Value Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / 'value_loss.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 4: Entropy
    plt.figure(figsize=(10, 6))
    plt.plot(test_episodes, training_stats['entropy'], color='purple', linewidth=2.5, marker='o')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Entropy', fontsize=12)
    plt.title('Policy Entropy (Should Decrease Over Time)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / 'entropy.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 5: Episode Outcomes
    plt.figure(figsize=(10, 6))
    capture_rates = np.array(training_stats['capture_rates']) * 100
    target_rates = np.array(training_stats['target_rates']) * 100
    plt.plot(test_episodes, capture_rates, color='blue', linewidth=2.5, marker='o', markersize=5, label='Capture Rate')
    plt.plot(test_episodes, target_rates, color='red', linewidth=2.5, marker='s', markersize=5, label='Target Reached Rate')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Rate (%)', fontsize=12)
    plt.title('Episode Outcomes', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 105])
    plt.tight_layout()
    plt.savefig(save_path / 'episode_outcomes.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nAll plots saved to: {save_path}")
    print("  - rewards.png")
    print("  - policy_loss.png")
    print("  - value_loss.png")
    print("  - entropy.png")
    print("  - episode_outcomes.png")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    from interception_env import Interception
    
    save_directory = 'single_agent_results'
    
    env = Interception(
        boundary_size=300,  # Smaller space = easier to learn
        max_steps=2000,     # More time
        reward_catch=100,
        reward_target_reached=-100,
        reward_per_step=-0.05,  # Less time pressure
        reward_closer=5,    # Much stronger signal
        reward_further=-5,
        max_accel=1000,
        interception_zone_radius=100
    )
    
    agent, training_stats = train_single_agent(
        env, 
        num_episodes=5000,
        test_interval=100,
        num_test_episodes=20,
        save_dir=save_directory
    )
    
    plot_single_agent_results(training_stats, window=100, save_dir=save_directory)
    
    print("\n" + "="*80)
    print(f"ALL FILES SAVED TO: {Path(save_directory).absolute()}")
    print("="*80)
    print("  best_pursuer_single_agent.pth  - Best model (highest capture rate)")
    print("  final_pursuer_single_agent.pth - Final model")
    print("  pursuer_single_ep*.pth         - Checkpoints every 500 episodes")
    print("  training_stats_single_agent.pkl - Training statistics")
    print("  rewards.png, policy_loss.png, value_loss.png, entropy.png, episode_outcomes.png")
    print("="*80)
    print(f"\nFinal capture rate: {training_stats['capture_rates'][-1]*100:.1f}%")
    print(f"Best capture rate: {max(training_stats['capture_rates'])*100:.1f}%")
    print("\n" + "="*80)
    print("KEY DIAGNOSTICS TO CHECK:")
    print("="*80)
    print("1. Entropy should DECREASE over time (policy becoming more deterministic)")
    print("2. Policy loss should stabilize (not oscillate wildly)")
    print("3. Value loss should decrease (value function improving)")
    print("4. Capture rate should INCREASE steadily")
    print("5. If capture rate stays low (<30%), the algorithm may need tuning")
    print("="*80)