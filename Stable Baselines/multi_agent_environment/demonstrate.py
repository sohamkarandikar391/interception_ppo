"""
Demonstration script for trained multi-agent pursuit-evasion policies.
Load saved models and visualize the learned behaviors.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import time

# Import your environment
from interception_multi_agent_env import MultiAgentInterception

# ============================================================================
# COPY ACTOR-CRITIC ARCHITECTURE (must match training)
# ============================================================================

class ActorCritic(nn.Module):
    """Actor-Critic network for continuous control"""
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        self.actor_logstd = nn.Parameter(torch.zeros(action_dim))
        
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
        return mean, None, None  # Deterministic for demo


# ============================================================================
# LOAD TRAINED MODELS
# ============================================================================

def load_agents(pursuer_path='best_pursuer_policy.pth', 
                intruder_path='best_intruder_policy.pth',
                obs_dim=10, action_dim=2):
    """Load trained agent policies"""
    
    pursuer_policy = ActorCritic(obs_dim, action_dim)
    intruder_policy = ActorCritic(obs_dim, action_dim)
    
    try:
        pursuer_policy.load_state_dict(torch.load(pursuer_path))
        intruder_policy.load_state_dict(torch.load(intruder_path))
        print(f"✓ Loaded policies from {pursuer_path} and {intruder_path}")
    except FileNotFoundError as e:
        print(f"✗ Error loading policies: {e}")
        print("  Make sure you've trained the agents first!")
        return None, None
    
    pursuer_policy.eval()
    intruder_policy.eval()
    
    return pursuer_policy, intruder_policy


# ============================================================================
# DEMONSTRATION FUNCTIONS
# ============================================================================

def run_episode(env, pursuer_policy, intruder_policy, render=True, render_delay=0.01):
    """
    Run a single episode with trained policies and optionally render.
    
    Returns:
        trajectory: Dictionary with positions, velocities, and rewards over time
    """
    (pursuer_obs, intruder_obs), _ = env.reset()
    
    trajectory = {
        'pursuer_positions': [env.pursuer_pos.copy()],
        'intruder_positions': [env.intruder_pos.copy()],
        'pursuer_velocities': [env.pursuer_vel.copy()],
        'intruder_velocities': [env.intruder_vel.copy()],
        'pursuer_rewards': [],
        'intruder_rewards': [],
    }
    
    done = False
    step = 0
    total_pursuer_reward = 0
    total_intruder_reward = 0
    
    if render:
        env.render()
        time.sleep(0.5)  # Initial pause
    
    while not done and step < 2000:
        # Get actions from policies (deterministic)
        with torch.no_grad():
            pursuer_action, _, _ = pursuer_policy.get_action(
                torch.FloatTensor(pursuer_obs).unsqueeze(0), deterministic=True
            )
            intruder_action, _, _ = intruder_policy.get_action(
                torch.FloatTensor(intruder_obs).unsqueeze(0), deterministic=True
            )
        
        pursuer_action = pursuer_action[0].numpy()
        intruder_action = intruder_action[0].numpy()
        
        # Step environment
        (pursuer_obs, intruder_obs), (p_reward, i_reward), terminated, truncated, info = \
            env.step(pursuer_action, intruder_action)
        
        # Store trajectory
        trajectory['pursuer_positions'].append(env.pursuer_pos.copy())
        trajectory['intruder_positions'].append(env.intruder_pos.copy())
        trajectory['pursuer_velocities'].append(env.pursuer_vel.copy())
        trajectory['intruder_velocities'].append(env.intruder_vel.copy())
        trajectory['pursuer_rewards'].append(p_reward)
        trajectory['intruder_rewards'].append(i_reward)
        
        total_pursuer_reward += p_reward
        total_intruder_reward += i_reward
        
        done = terminated or truncated
        step += 1
        
        if render:
            env.render()
            time.sleep(render_delay)
    
    result = info.get('reason', 'timeout')
    
    print(f"\nEpisode completed in {step} steps")
    print(f"Result: {result}")
    print(f"Pursuer reward: {total_pursuer_reward:.2f}")
    print(f"Intruder reward: {total_intruder_reward:.2f}")
    
    if render:
        time.sleep(1.0)  # Final pause
    
    return trajectory, result, step


def plot_trajectory(trajectory, env_config):
    """
    Plot the trajectory of both agents.
    """
    pursuer_pos = np.array(trajectory['pursuer_positions'])
    intruder_pos = np.array(trajectory['intruder_positions'])
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Draw arena
    boundary_limit = env_config['boundary_size'] / 2
    boundary_rect = patches.Rectangle(
        (-boundary_limit, -boundary_limit),
        env_config['boundary_size'],
        env_config['boundary_size'],
        fill=False,
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(boundary_rect)
    
    # Draw interception zone
    interception_circle = patches.Circle(
        env_config['target_position'],
        env_config['interception_zone_radius'],
        color='lightgreen',
        alpha=0.3,
        label='Interception Zone'
    )
    ax.add_patch(interception_circle)
    
    # Draw target
    target_circle = patches.Circle(
        env_config['target_position'],
        env_config['target_radius'],
        color='black',
        fill=True
    )
    ax.add_patch(target_circle)
    
    # Plot trajectories
    ax.plot(pursuer_pos[:, 0], pursuer_pos[:, 1], 'b-', linewidth=2, alpha=0.7, label='Pursuer')
    ax.plot(intruder_pos[:, 0], intruder_pos[:, 1], 'r-', linewidth=2, alpha=0.7, label='Intruder')
    
    # Mark start positions
    ax.plot(pursuer_pos[0, 0], pursuer_pos[0, 1], 'bo', markersize=12, label='Pursuer Start')
    ax.plot(intruder_pos[0, 0], intruder_pos[0, 1], 'ro', markersize=12, label='Intruder Start')
    
    # Mark end positions
    ax.plot(pursuer_pos[-1, 0], pursuer_pos[-1, 1], 'bs', markersize=15, label='Pursuer End')
    ax.plot(intruder_pos[-1, 0], intruder_pos[-1, 1], 'rs', markersize=15, label='Intruder End')
    
    # Add arrows to show direction at intervals
    arrow_interval = max(1, len(pursuer_pos) // 20)
    for i in range(0, len(pursuer_pos)-1, arrow_interval):
        ax.arrow(pursuer_pos[i, 0], pursuer_pos[i, 1],
                pursuer_pos[i+1, 0] - pursuer_pos[i, 0],
                pursuer_pos[i+1, 1] - pursuer_pos[i, 1],
                head_width=10, head_length=15, fc='blue', ec='blue', alpha=0.5)
        ax.arrow(intruder_pos[i, 0], intruder_pos[i, 1],
                intruder_pos[i+1, 0] - intruder_pos[i, 0],
                intruder_pos[i+1, 1] - intruder_pos[i, 1],
                head_width=10, head_length=15, fc='red', ec='red', alpha=0.5)
    
    ax.set_xlim(-boundary_limit, boundary_limit)
    ax.set_ylim(-boundary_limit, boundary_limit)
    ax.set_aspect('equal')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Pursuit-Evasion Trajectory', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('trajectory.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_rewards_over_time(trajectory):
    """Plot rewards accumulated over time"""
    pursuer_rewards = np.array(trajectory['pursuer_rewards'])
    intruder_rewards = np.array(trajectory['intruder_rewards'])
    
    pursuer_cumulative = np.cumsum(pursuer_rewards)
    intruder_cumulative = np.cumsum(intruder_rewards)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Instantaneous rewards
    ax1.plot(pursuer_rewards, 'b-', label='Pursuer', alpha=0.7)
    ax1.plot(intruder_rewards, 'r-', label='Intruder', alpha=0.7)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Instantaneous Reward')
    ax1.set_title('Rewards at Each Step')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative rewards
    ax2.plot(pursuer_cumulative, 'b-', linewidth=2, label='Pursuer')
    ax2.plot(intruder_cumulative, 'r-', linewidth=2, label='Intruder')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Cumulative Reward')
    ax2.set_title('Cumulative Rewards Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rewards_over_time.png', dpi=150, bbox_inches='tight')
    plt.show()


def run_multiple_demos(env, pursuer_policy, intruder_policy, num_demos=10):
    """Run multiple demonstrations and collect statistics"""
    results = {
        'catch': 0,
        'target_reached': 0,
        'timeout': 0,
        'steps': [],
        'pursuer_rewards': [],
        'intruder_rewards': []
    }
    
    print("\n" + "="*80)
    print(f"Running {num_demos} demonstration episodes...")
    print("="*80)
    
    for i in range(num_demos):
        trajectory, result, steps = run_episode(env, pursuer_policy, intruder_policy, 
                                               render=False, render_delay=0)
        
        results['steps'].append(steps)
        results['pursuer_rewards'].append(sum(trajectory['pursuer_rewards']))
        results['intruder_rewards'].append(sum(trajectory['intruder_rewards']))
        
        if result == 'catch':
            results['catch'] += 1
        elif result == 'target_reached':
            results['target_reached'] += 1
        else:
            results['timeout'] += 1
        
        print(f"Demo {i+1}/{num_demos}: {result} in {steps} steps")
    
    # Print statistics
    print("\n" + "="*80)
    print("DEMONSTRATION STATISTICS")
    print("="*80)
    print(f"Captures: {results['catch']}/{num_demos} ({results['catch']/num_demos*100:.1f}%)")
    print(f"Target Reached: {results['target_reached']}/{num_demos} ({results['target_reached']/num_demos*100:.1f}%)")
    print(f"Timeouts: {results['timeout']}/{num_demos} ({results['timeout']/num_demos*100:.1f}%)")
    print(f"\nAverage steps: {np.mean(results['steps']):.1f} ± {np.std(results['steps']):.1f}")
    print(f"Pursuer reward: {np.mean(results['pursuer_rewards']):.2f} ± {np.std(results['pursuer_rewards']):.2f}")
    print(f"Intruder reward: {np.mean(results['intruder_rewards']):.2f} ± {np.std(results['intruder_rewards']):.2f}")
    print("="*80)
    
    return results


# ============================================================================
# MAIN DEMONSTRATION
# ============================================================================

def main():
    print("="*80)
    print("MULTI-AGENT PURSUIT-EVASION DEMONSTRATION")
    print("="*80)
    
    # Load trained policies
    pursuer_policy, intruder_policy = load_agents(
        pursuer_path='best_pursuer_policy.pth',
        intruder_path='best_intruder_policy.pth'
    )
    
    if pursuer_policy is None or intruder_policy is None:
        print("\nCannot proceed without trained policies.")
        print("Please run the training script first!")
        return
    
    # Create environment
    env = MultiAgentInterception(
        boundary_size=500,
        max_steps=1000,
        reward_catch=100,
        reward_target_reached=-100,
    )
    
    env_config = {
        'boundary_size': 500,
        'target_position': np.array([0.0, 0.0]),
        'target_radius': 30,
        'interception_zone_radius': 200,
    }
    
    # Run a single visual demonstration
    print("\n" + "="*80)
    print("Running visual demonstration...")
    print("="*80)
    trajectory, result, steps = run_episode(env, pursuer_policy, intruder_policy, 
                                            render=True, render_delay=0.01)
    
    # Plot trajectory
    print("\nGenerating trajectory plot...")
    plot_trajectory(trajectory, env_config)
    
    # Plot rewards over time
    print("Generating rewards plot...")
    plot_rewards_over_time(trajectory)
    
    # Run multiple demos for statistics
    results = run_multiple_demos(env, pursuer_policy, intruder_policy, num_demos=50)
    
    # Close environment
    env.close()
    
    print("\n✓ Demonstration complete!")
    print("\nGenerated files:")
    print("  - trajectory.png")
    print("  - rewards_over_time.png")


if __name__ == "__main__":
    main()