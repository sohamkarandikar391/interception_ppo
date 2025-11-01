import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from collections import deque

# Import your multi-agent environment
# from multiagent_interception import MultiAgentInterception

# ============================================================================
# PPO AGENT IMPLEMENTATION
# ============================================================================

class ActorCritic(nn.Module):
    """Actor-Critic network for continuous control"""
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (policy)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        # Learnable log standard deviation
        self.actor_logstd = nn.Parameter(torch.zeros(action_dim))
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, obs):
        return self.feature(obs)
    
    def get_action(self, obs, deterministic=False):
        features = self.forward(obs)
        mean = self.actor_mean(features)
        
        if deterministic:
            return mean, None, None
        
        std = torch.exp(self.actor_logstd).clamp(-20, 2)  # Clamp for stability
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, dist.entropy().sum(dim=-1)
    
    def get_value(self, obs):
        features = self.forward(obs)
        return self.critic(features).squeeze(-1)
    
    def evaluate_actions(self, obs, actions):
        features = self.forward(obs)
        mean = self.actor_mean(features)
        std = torch.exp(self.actor_logstd).clamp(-20, 2)
        dist = Normal(mean, std)
        
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(features).squeeze(-1)
        
        return log_prob, entropy, value


class PPOAgent:
    """PPO agent for training"""
    def __init__(self, obs_dim, action_dim, name, 
                 lr=3e-4, gamma=0.99, gae_lambda=0.95, 
                 clip_epsilon=0.2, epochs=10, batch_size=64):
        self.name = name
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.policy = ActorCritic(obs_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # Experience buffer
        self.buffer = {
            'obs': [], 'actions': [], 'rewards': [], 'values': [],
            'log_probs': [], 'dones': []
        }
    
    def select_action(self, obs, deterministic=False):
        """Select action given observation"""
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, _ = self.policy.get_action(obs_tensor, deterministic)
            value = self.policy.get_value(obs_tensor)
        
        return action[0].numpy(), log_prob.item() if log_prob is not None else None, value.item()
    
    def store_transition(self, obs, action, reward, value, log_prob, done):
        """Store transition in replay buffer"""
        self.buffer['obs'].append(obs)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['values'].append(value)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['dones'].append(done)
    
    def compute_gae(self, next_value):
        """Compute Generalized Advantage Estimation"""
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
        """Update policy using PPO"""
        if len(self.buffer['obs']) == 0:
            return {}
        
        # Compute advantages
        next_value = self.policy.get_value(
            torch.FloatTensor(next_obs).unsqueeze(0)
        ).item()
        advantages, returns = self.compute_gae(next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        obs = torch.FloatTensor(np.array(self.buffer['obs']))
        actions = torch.FloatTensor(np.array(self.buffer['actions']))
        old_log_probs = torch.FloatTensor(np.array(self.buffer['log_probs']))
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)
        
        # PPO update for multiple epochs
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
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
                
                # Evaluate actions
                log_probs, entropy, values = self.policy.evaluate_actions(batch_obs, batch_actions)
                
                # Policy loss (clipped)
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = 0.5 * (batch_returns - values).pow(2).mean()
                
                # Entropy bonus for exploration
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                updates += 1
        
        # Clear buffer
        for key in self.buffer:
            self.buffer[key] = []
        
        return {
            'loss': total_loss / updates,
            'policy_loss': total_policy_loss / updates,
            'value_loss': total_value_loss / updates
        }


# ============================================================================
# TESTING FUNCTION
# ============================================================================

def test_agents(env, pursuer_agent, intruder_agent, num_test_episodes=20):
    """
    Test agents with deterministic policy (no exploration).
    Returns statistics for both agents.
    """
    test_pursuer_rewards = []
    test_intruder_rewards = []
    test_capture_count = 0
    test_target_reached_count = 0
    test_timeout_count = 0
    
    for _ in range(num_test_episodes):
        (pursuer_obs, intruder_obs), _ = env.reset()
        done = False
        episode_reward_pursuer = 0
        episode_reward_intruder = 0
        
        while not done:
            # Use DETERMINISTIC actions (no exploration)
            pursuer_action, _, _ = pursuer_agent.select_action(pursuer_obs, deterministic=True)
            intruder_action, _, _ = intruder_agent.select_action(intruder_obs, deterministic=True)
            
            (pursuer_obs, intruder_obs), (p_reward, i_reward), terminated, truncated, info = \
                env.step(pursuer_action, intruder_action)
            
            episode_reward_pursuer += p_reward
            episode_reward_intruder += i_reward
            done = terminated or truncated
        
        test_pursuer_rewards.append(episode_reward_pursuer)
        test_intruder_rewards.append(episode_reward_intruder)
        
        # Track outcomes
        if 'reason' in info:
            if info['reason'] == 'catch':
                test_capture_count += 1
            elif info['reason'] == 'target_reached':
                test_target_reached_count += 1
        else:
            test_timeout_count += 1
    
    return {
        'pursuer_mean': np.mean(test_pursuer_rewards),
        'pursuer_std': np.std(test_pursuer_rewards),
        'intruder_mean': np.mean(test_intruder_rewards),
        'intruder_std': np.std(test_intruder_rewards),
        'capture_rate': test_capture_count / num_test_episodes,
        'target_rate': test_target_reached_count / num_test_episodes,
        'timeout_rate': test_timeout_count / num_test_episodes,
    }


# ============================================================================
# MULTI-AGENT TRAINING LOOP WITH PERIODIC TESTING
# ============================================================================

def train_simultaneous(env, num_episodes=5000, test_interval=100, num_test_episodes=20):
    """
    Train both pursuer and intruder simultaneously with periodic testing.
    
    Args:
        env: Multi-agent environment
        num_episodes: Total training episodes
        test_interval: Test every N episodes
        num_test_episodes: Number of episodes to run during each test
    """
    # Create TWO separate agents
    obs_dim = 10  # From your environment
    action_dim = 2  # 2D acceleration
    
    pursuer_agent = PPOAgent(obs_dim, action_dim, name="Pursuer", lr=3e-4)
    intruder_agent = PPOAgent(obs_dim, action_dim, name="Intruder", lr=3e-4)
    
    # Tracking metrics
    training_stats = {
        'episodes': [],
        'pursuer_train_rewards': [],
        'intruder_train_rewards': [],
        'pursuer_test_rewards_mean': [],
        'pursuer_test_rewards_std': [],
        'intruder_test_rewards_mean': [],
        'intruder_test_rewards_std': [],
        'capture_rates': [],
        'target_rates': [],
    }
    
    capture_history = deque(maxlen=100)
    target_reached_history = deque(maxlen=100)
    
    # For saving best models
    best_capture_rate = 0.0
    best_test_reward_pursuer = float('-inf')
    
    print("=" * 80)
    print("MULTI-AGENT RL: SIMULTANEOUS TRAINING WITH TESTING")
    print("=" * 80)
    print(f"Training for {num_episodes} episodes")
    print(f"Testing every {test_interval} episodes with {num_test_episodes} test episodes")
    print("=" * 80)
    print("\nStarting training...\n")
    
    for episode in range(num_episodes):
        # Print progress every episode (live updates)
        print(f"\rEpisode {episode + 1}/{num_episodes} ", end='', flush=True)
        # ========================================
        # TRAINING EPISODE
        # ========================================
        (pursuer_obs, intruder_obs), _ = env.reset()
        
        episode_reward_pursuer = 0
        episode_reward_intruder = 0
        done = False
        step_count = 0
        
        while not done:
            # Both agents act
            pursuer_action, pursuer_log_prob, pursuer_value = \
                pursuer_agent.select_action(pursuer_obs)
            intruder_action, intruder_log_prob, intruder_value = \
                intruder_agent.select_action(intruder_obs)
            
            # Environment step
            (next_pursuer_obs, next_intruder_obs), \
            (pursuer_reward, intruder_reward), \
            terminated, truncated, info = env.step(pursuer_action, intruder_action)
            
            done = terminated or truncated
            
            # Store experiences
            pursuer_agent.store_transition(
                pursuer_obs, pursuer_action, pursuer_reward,
                pursuer_value, pursuer_log_prob, done
            )
            intruder_agent.store_transition(
                intruder_obs, intruder_action, intruder_reward,
                intruder_value, intruder_log_prob, done
            )
            
            pursuer_obs = next_pursuer_obs
            intruder_obs = next_intruder_obs
            
            episode_reward_pursuer += pursuer_reward
            episode_reward_intruder += intruder_reward
            step_count += 1
        
        # Update both agents
        pursuer_agent.update(next_pursuer_obs)
        intruder_agent.update(next_intruder_obs)
        
        # Track training rewards
        training_stats['pursuer_train_rewards'].append(episode_reward_pursuer)
        training_stats['intruder_train_rewards'].append(episode_reward_intruder)
        
        if 'reason' in info:
            capture_history.append(1 if info['reason'] == 'catch' else 0)
            target_reached_history.append(1 if info['reason'] == 'target_reached' else 0)
        else:
            capture_history.append(0)
            target_reached_history.append(0)
        
        # ========================================
        # PERIODIC TESTING
        # ========================================
        if (episode + 1) % test_interval == 0:
            test_results = test_agents(env, pursuer_agent, intruder_agent, num_test_episodes)
            
            training_stats['episodes'].append(episode + 1)
            training_stats['pursuer_test_rewards_mean'].append(test_results['pursuer_mean'])
            training_stats['pursuer_test_rewards_std'].append(test_results['pursuer_std'])
            training_stats['intruder_test_rewards_mean'].append(test_results['intruder_mean'])
            training_stats['intruder_test_rewards_std'].append(test_results['intruder_std'])
            training_stats['capture_rates'].append(test_results['capture_rate'])
            training_stats['target_rates'].append(test_results['target_rate'])
            
            # Logging
            avg_train_pursuer = np.mean(training_stats['pursuer_train_rewards'][-test_interval:])
            avg_train_intruder = np.mean(training_stats['intruder_train_rewards'][-test_interval:])
            capture_rate_train = np.mean(capture_history) * 100
            
            print(f"\n{'='*80}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*80}")
            print(f"TRAINING (last {test_interval} episodes):")
            print(f"  Pursuer Avg: {avg_train_pursuer:.2f}")
            print(f"  Intruder Avg: {avg_train_intruder:.2f}")
            print(f"  Capture Rate: {capture_rate_train:.1f}%")
            print(f"\nTESTING ({num_test_episodes} episodes, deterministic):")
            print(f"  Pursuer: {test_results['pursuer_mean']:.2f} ± {test_results['pursuer_std']:.2f}")
            print(f"  Intruder: {test_results['intruder_mean']:.2f} ± {test_results['intruder_std']:.2f}")
            print(f"  Capture Rate: {test_results['capture_rate']*100:.1f}%")
            print(f"  Target Reached Rate: {test_results['target_rate']*100:.1f}%")
            print(f"  Timeout Rate: {test_results['timeout_rate']*100:.1f}%")
            print("-" * 80)
            
            # Save best models based on capture rate
            if test_results['capture_rate'] > best_capture_rate:
                best_capture_rate = test_results['capture_rate']
                torch.save(pursuer_agent.policy.state_dict(), 'best_pursuer_policy.pth')
                torch.save(intruder_agent.policy.state_dict(), 'best_intruder_policy.pth')
                print(f"  *** New best capture rate: {best_capture_rate*100:.1f}% - Models saved! ***")
            
            # Save checkpoint every 500 episodes
            if (episode + 1) % 500 == 0:
                torch.save(pursuer_agent.policy.state_dict(), f'pursuer_policy_ep{episode+1}.pth')
                torch.save(intruder_agent.policy.state_dict(), f'intruder_policy_ep{episode+1}.pth')
                print(f"  Checkpoint saved at episode {episode+1}")
    
    # Save final models
    torch.save(pursuer_agent.policy.state_dict(), 'final_pursuer_policy.pth')
    torch.save(intruder_agent.policy.state_dict(), 'final_intruder_policy.pth')
    
    # Save training stats
    import pickle
    with open('training_stats.pkl', 'wb') as f:
        pickle.dump(training_stats, f)
    print("\nFinal models and training stats saved!")
    
    return pursuer_agent, intruder_agent, training_stats


# ============================================================================
# ADVANCED VISUALIZATION
# ============================================================================

def plot_training_results(training_stats, window=100):
    """
    Create comprehensive plots with:
    - Training rewards (raw + rolling average)
    - Testing rewards (mean + std deviation band)
    - All on the same plots for comparison
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Extract data
    train_episodes = np.arange(len(training_stats['pursuer_train_rewards']))
    test_episodes = np.array(training_stats['episodes'])
    
    pursuer_train = np.array(training_stats['pursuer_train_rewards'])
    intruder_train = np.array(training_stats['intruder_train_rewards'])
    
    pursuer_test_mean = np.array(training_stats['pursuer_test_rewards_mean'])
    pursuer_test_std = np.array(training_stats['pursuer_test_rewards_std'])
    intruder_test_mean = np.array(training_stats['intruder_test_rewards_mean'])
    intruder_test_std = np.array(training_stats['intruder_test_rewards_std'])
    
    # Calculate rolling averages
    def rolling_average(data, window):
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    pursuer_train_smooth = rolling_average(pursuer_train, window)
    intruder_train_smooth = rolling_average(intruder_train, window)
    train_smooth_episodes = train_episodes[window-1:] if len(pursuer_train) >= window else train_episodes
    
    # ========================================
    # 1. PURSUER REWARDS
    # ========================================
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Training: raw (translucent) + rolling average (bold)
    ax1.plot(train_episodes, pursuer_train, alpha=0.2, color='blue', linewidth=0.5, label='Training (raw)')
    ax1.plot(train_smooth_episodes, pursuer_train_smooth, color='blue', linewidth=2.5, label=f'Training (rolling avg {window})')
    
    # Testing: mean (bold) + std band (translucent)
    ax1.plot(test_episodes, pursuer_test_mean, color='red', linewidth=2.5, marker='o', markersize=4, label='Testing (mean)')
    ax1.fill_between(test_episodes, 
                      pursuer_test_mean - pursuer_test_std, 
                      pursuer_test_mean + pursuer_test_std,
                      color='red', alpha=0.2, label='Testing (±1 std)')
    
    ax1.set_xlabel('Episode', fontsize=11)
    ax1.set_ylabel('Reward', fontsize=11)
    ax1.set_title('Pursuer Rewards: Training vs Testing', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ========================================
    # 2. INTRUDER REWARDS
    # ========================================
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Training: raw (translucent) + rolling average (bold)
    ax2.plot(train_episodes, intruder_train, alpha=0.2, color='green', linewidth=0.5, label='Training (raw)')
    ax2.plot(train_smooth_episodes, intruder_train_smooth, color='green', linewidth=2.5, label=f'Training (rolling avg {window})')
    
    # Testing: mean (bold) + std band (translucent)
    ax2.plot(test_episodes, intruder_test_mean, color='orange', linewidth=2.5, marker='o', markersize=4, label='Testing (mean)')
    ax2.fill_between(test_episodes, 
                      intruder_test_mean - intruder_test_std, 
                      intruder_test_mean + intruder_test_std,
                      color='orange', alpha=0.2, label='Testing (±1 std)')
    
    ax2.set_xlabel('Episode', fontsize=11)
    ax2.set_ylabel('Reward', fontsize=11)
    ax2.set_title('Intruder Rewards: Training vs Testing', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # ========================================
    # 3. REWARD SUM (Zero-Sum Check)
    # ========================================
    ax3 = fig.add_subplot(gs[1, 0])
    
    train_sum = pursuer_train + intruder_train
    train_sum_smooth = rolling_average(train_sum, window)
    test_sum = pursuer_test_mean + intruder_test_mean
    
    ax3.plot(train_episodes, train_sum, alpha=0.2, color='purple', linewidth=0.5)
    ax3.plot(train_smooth_episodes, train_sum_smooth, color='purple', linewidth=2.5, label='Training sum')
    ax3.plot(test_episodes, test_sum, color='brown', linewidth=2.5, marker='o', markersize=4, label='Testing sum')
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=2, label='Zero-sum line')
    
    ax3.set_xlabel('Episode', fontsize=11)
    ax3.set_ylabel('Sum of Rewards', fontsize=11)
    ax3.set_title('Reward Sum (Should be ≈0 for Zero-Sum)', fontsize=13, fontweight='bold')
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # ========================================
    # 4. REWARD DIFFERENCE (Who's Winning)
    # ========================================
    ax4 = fig.add_subplot(gs[1, 1])
    
    train_diff = pursuer_train - intruder_train
    train_diff_smooth = rolling_average(train_diff, window)
    test_diff = pursuer_test_mean - intruder_test_mean
    
    ax4.plot(train_episodes, train_diff, alpha=0.2, color='teal', linewidth=0.5)
    ax4.plot(train_smooth_episodes, train_diff_smooth, color='teal', linewidth=2.5, label='Training difference')
    ax4.plot(test_episodes, test_diff, color='maroon', linewidth=2.5, marker='o', markersize=4, label='Testing difference')
    ax4.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax4.set_xlabel('Episode', fontsize=11)
    ax4.set_ylabel('Pursuer - Intruder Reward', fontsize=11)
    ax4.set_title('Reward Difference (Positive = Pursuer Winning)', fontsize=13, fontweight='bold')
    ax4.legend(loc='best', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # ========================================
    # 5. CAPTURE AND TARGET RATES
    # ========================================
    ax5 = fig.add_subplot(gs[2, :])
    
    capture_rates = np.array(training_stats['capture_rates']) * 100
    target_rates = np.array(training_stats['target_rates']) * 100
    timeout_rates = (1 - np.array(training_stats['capture_rates']) - np.array(training_stats['target_rates'])) * 100
    
    ax5.plot(test_episodes, capture_rates, color='blue', linewidth=2.5, marker='o', markersize=5, label='Capture Rate')
    ax5.plot(test_episodes, target_rates, color='red', linewidth=2.5, marker='s', markersize=5, label='Target Reached Rate')
    ax5.plot(test_episodes, timeout_rates, color='gray', linewidth=2.5, marker='^', markersize=5, label='Timeout Rate')
    
    ax5.set_xlabel('Episode', fontsize=11)
    ax5.set_ylabel('Rate (%)', fontsize=11)
    ax5.set_title('Episode Outcomes (Testing)', fontsize=13, fontweight='bold')
    ax5.legend(loc='best', fontsize=10)
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim([0, 105])
    
    plt.suptitle('Multi-Agent RL Training Results', fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Import your environment
    from interception_multi_agent_env import MultiAgentInterception
    
    # Create environment
    env = MultiAgentInterception(
        boundary_size=500,
        max_steps=1000,
        reward_catch=100,
        reward_target_reached=-100,
    )
    
    # Train agents with periodic testing
    pursuer_agent, intruder_agent, training_stats = train_simultaneous(
        env, 
        num_episodes=5000,
        test_interval=100,  # Test every 100 episodes
        num_test_episodes=20  # Run 20 test episodes each time
    )
    
    # Visualize training results
    plot_training_results(training_stats, window=100)
    
    print("\n" + "="*80)
    print("SAVED FILES:")
    print("="*80)
    print("  best_pursuer_policy.pth    - Best pursuer model (highest capture rate)")
    print("  best_intruder_policy.pth   - Best intruder model")
    print("  final_pursuer_policy.pth   - Final pursuer model")
    print("  final_intruder_policy.pth  - Final intruder model")
    print("  pursuer_policy_ep*.pth     - Checkpoints every 500 episodes")
    print("  intruder_policy_ep*.pth    - Checkpoints every 500 episodes")
    print("  training_stats.pkl         - Training statistics")
    print("  training_results.png       - Training plots")
    print("="*80)
    print(f"\nFinal test capture rate: {training_stats['capture_rates'][-1]*100:.1f}%")
    print(f"Best capture rate: {max(training_stats['capture_rates'])*100:.1f}%")