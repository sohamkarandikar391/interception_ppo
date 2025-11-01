import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class MultiAgentInterception(gym.Env):
    """
    Multi-agent version where BOTH pursuer and intruder are controlled by RL agents.
    This is a zero-sum game: intruder_reward = -pursuer_reward
    """

    def __init__(self, 
                boundary_size = 500,
                target_position = None,
                capture_radius = 20,
                target_radius = 30,
                interception_zone_radius = 200,
                dt = 0.01,
                max_accel = 1000,
                max_velocity = 50,
                initial_max_velocity = 5,
                max_steps = 10000,
                reward_catch = 100,
                reward_target_reached = -100,
                reward_pursuer_out = -10,
                reward_intruder_out = 0,
                reward_per_step = -0.01,
                reward_closer = 1,
                reward_further = -1,
                max_intruder_accel = 1000,  # Now intruder has same capability as pursuer
                 ):
        super().__init__()

        self.boundary_size = boundary_size
        self.boundary_limit = self.boundary_size/2

        self.target_position = np.array(target_position if target_position is not None else [0.0, 0.0], dtype=np.float32)

        self.capture_radius = capture_radius
        self.target_radius = target_radius
        self.interception_zone_radius = interception_zone_radius
        self.dt = dt

        self.max_accel = max_accel
        self.max_velocity = max_velocity
        self.initial_max_velocity = initial_max_velocity
        self.max_steps = max_steps
        self.reward_catch = reward_catch
        self.reward_target_reached = reward_target_reached
        self.reward_pursuer_out = reward_pursuer_out
        self.reward_intruder_out = reward_intruder_out
        self.reward_per_step = reward_per_step
        self.reward_closer = reward_closer
        self.reward_further = reward_further
        self.max_intruder_accel = max_intruder_accel

        # ACTION SPACE: Same for both agents
        self.action_space = spaces.Box(
            low=-1*self.max_accel,
            high = self.max_accel,
            shape=(2,),
            dtype=np.float32
        )

        # OBSERVATION SPACE: Same structure for both agents (but different perspectives)
        obs_bound = self.boundary_limit
        self.observation_space = spaces.Box(
            low=np.array([-obs_bound, -obs_bound, -self.max_velocity, -self.max_velocity, 
                          -obs_bound*2, -obs_bound*2, -self.max_velocity*2, -self.max_velocity*2,
                          -obs_bound, -obs_bound], dtype=np.float32),
            high=np.array([obs_bound, obs_bound, self.max_velocity, self.max_velocity, 
                          obs_bound*2, obs_bound*2, self.max_velocity*2, self.max_velocity*2,
                          obs_bound, obs_bound], dtype=np.float32),
            dtype=np.float32
        )

        self.pursuer_pos = np.zeros(2, dtype=np.float32)
        self.pursuer_vel = np.zeros(2, dtype=np.float32)
        self.intruder_pos = np.zeros(2, dtype=np.float32)
        self.intruder_vel = np.zeros(2, dtype=np.float32)

        self.current_step = 0
        self.prev_dist = None

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.current_step = 0
        self.prev_dist = None
        
        # Initialize pursuer within interception zone
        pursuer_dist = np.random.uniform(0, self.interception_zone_radius)
        pursuer_angle = np.random.uniform(0, 2*np.pi)

        self.pursuer_pos = self.target_position + np.array([
            pursuer_dist*np.cos(pursuer_angle),
            pursuer_dist*np.sin(pursuer_angle)
        ], dtype=np.float32)

        self.pursuer_vel = np.random.uniform(-self.initial_max_velocity, self.initial_max_velocity, size=2).astype(np.float32)
        
        # Initialize intruder outside interception zone
        safety_margin = 20.0
        intruder_radius = np.random.uniform(
            self.interception_zone_radius,
            self.boundary_limit - safety_margin
        )
        intruder_angle = np.random.uniform(0, 2 * np.pi)
        self.intruder_pos = self.target_position + np.array([
            intruder_radius * np.cos(intruder_angle),
            intruder_radius * np.sin(intruder_angle)
        ], dtype=np.float32)

        self.intruder_vel = np.random.uniform(-self.initial_max_velocity, self.initial_max_velocity, size=2).astype(np.float32)

        # Return observations for BOTH agents
        pursuer_obs, intruder_obs = self._get_observations()
        return (pursuer_obs, intruder_obs), {}

    def _get_observations(self):
        """
        Return separate observations for pursuer and intruder.
        Each agent sees the world from their own perspective.
        """
        # PURSUER'S OBSERVATION: [my_pos, my_vel, relative_to_intruder, relative_vel, target_pos]
        pursuer_obs = np.concatenate([
            self.pursuer_pos,
            self.pursuer_vel,
            self.intruder_pos - self.pursuer_pos,  # where is intruder relative to me?
            self.intruder_vel - self.pursuer_vel,  # relative velocity
            self.target_position  # where is the target?
        ]).astype(np.float32)

        # INTRUDER'S OBSERVATION: [my_pos, my_vel, relative_to_pursuer, relative_vel, target_pos]
        intruder_obs = np.concatenate([
            self.intruder_pos,
            self.intruder_vel,
            self.pursuer_pos - self.intruder_pos,  # where is pursuer relative to me?
            self.pursuer_vel - self.intruder_vel,  # relative velocity
            self.target_position  # where is the target?
        ]).astype(np.float32)

        return pursuer_obs, intruder_obs

    def _update_dynamics(self, pursuer_accel, intruder_accel):
        """Update physics for both agents"""
        # Pursuer dynamics
        self.pursuer_vel += pursuer_accel * self.dt
        pursuer_speed = np.linalg.norm(self.pursuer_vel)
        if pursuer_speed > self.max_velocity:
            self.pursuer_vel = self.pursuer_vel / pursuer_speed * self.max_velocity
        self.pursuer_pos += self.pursuer_vel * self.dt

        # Intruder dynamics
        self.intruder_vel += intruder_accel * self.dt
        intruder_speed = np.linalg.norm(self.intruder_vel)
        if intruder_speed > self.max_velocity:
            self.intruder_vel = self.intruder_vel / intruder_speed * self.max_velocity
        self.intruder_pos += self.intruder_vel * self.dt
    
    def _check_termination(self):
        """Check if episode should terminate"""
        dist_pursuer_intruder = np.linalg.norm(self.pursuer_pos - self.intruder_pos)
        if dist_pursuer_intruder <= self.capture_radius:
            return True, self.reward_catch, "catch"
        
        dist_intruder_target = np.linalg.norm(self.intruder_pos - self.target_position)
        if dist_intruder_target <= self.target_radius:
            return True, self.reward_target_reached, "target_reached"
        
        if (np.abs(self.pursuer_pos[0]) > self.boundary_limit or 
            np.abs(self.pursuer_pos[1]) > self.boundary_limit):
            return True, self.reward_pursuer_out, "pursuer_out"
        
        if (np.abs(self.intruder_pos[0]) > self.boundary_limit or 
            np.abs(self.intruder_pos[1]) > self.boundary_limit):
            return True, self.reward_intruder_out, "intruder_out"
        
        return False, 0.0, ""
    
    def _calculate_reward(self):
        """
        Calculate reward for pursuer. 
        Intruder gets NEGATIVE of this (zero-sum game).
        """
        reward = self.reward_per_step
        
        dist_pursuer_intruder = np.linalg.norm(self.pursuer_pos - self.intruder_pos)
        
        # Distance-based reward shaping
        if self.prev_dist is not None:
            if dist_pursuer_intruder < self.prev_dist:
                reward += self.reward_closer  # pursuer getting closer is good
            elif dist_pursuer_intruder > self.prev_dist:
                reward += self.reward_further  # pursuer getting further is bad
        
        self.prev_dist = dist_pursuer_intruder
        
        # Velocity alignment reward (pursuer moving toward intruder)
        to_intruder = self.intruder_pos - self.pursuer_pos
        pursuer_speed = np.linalg.norm(self.pursuer_vel)
        
        if dist_pursuer_intruder > 1e-6 and pursuer_speed > 1e-6:
            dir_to_intruder = to_intruder / dist_pursuer_intruder
            dir_velocity = self.pursuer_vel / pursuer_speed
            alignment = np.dot(dir_velocity, dir_to_intruder)
            reward += alignment
        
        return reward

    def step(self, pursuer_action, intruder_action):
        """
        CRITICAL CHANGE: Now accepts TWO actions (one from each agent).
        
        Args:
            pursuer_action: Action from pursuer agent (2D acceleration)
            intruder_action: Action from intruder agent (2D acceleration)
        
        Returns:
            observations: Tuple of (pursuer_obs, intruder_obs)
            rewards: Tuple of (pursuer_reward, intruder_reward) where they are opposite
            terminated: Episode ended due to capture/target/boundary
            truncated: Episode ended due to max steps
            info: Additional information
        """
        # Update both agents' dynamics
        self._update_dynamics(pursuer_action, intruder_action)
        
        # Check termination conditions
        terminated, termination_reward, reason = self._check_termination()
        
        if terminated:
            pursuer_reward = termination_reward
        else:
            pursuer_reward = self._calculate_reward()
        
        # ZERO-SUM: Intruder gets exact opposite reward
        intruder_reward = -pursuer_reward
        
        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        
        # Get observations for both agents
        pursuer_obs, intruder_obs = self._get_observations()
        
        info = {"reason": reason} if terminated else {}
        
        return (pursuer_obs, intruder_obs), (pursuer_reward, intruder_reward), terminated, truncated, info
    
    def render(self):
        """Visualization (unchanged from original)"""
        if not hasattr(self, 'fig'):
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            plt.ion()
        
        self.ax.clear()
        
        self.ax.set_xlim(-self.boundary_limit, self.boundary_limit)
        self.ax.set_ylim(-self.boundary_limit, self.boundary_limit)
        self.ax.set_aspect('equal')
        
        interception_circle = patches.Circle(
            self.target_position, 
            self.interception_zone_radius, 
            color='lightgreen', 
            alpha=0.3
        )
        self.ax.add_patch(interception_circle)
        
        boundary_rect = patches.Rectangle(
            (-self.boundary_limit, -self.boundary_limit),
            self.boundary_size,
            self.boundary_size,
            fill=False,
            edgecolor='black',
            linewidth=2
        )
        self.ax.add_patch(boundary_rect)
        
        target_circle = patches.Circle(
            self.target_position,
            self.target_radius,
            color='black',
            fill=True
        )
        self.ax.add_patch(target_circle)
        self.ax.text(
            self.target_position[0],
            self.target_position[1],
            'TARGET',
            ha='center',
            va='center',
            color='white',
            fontsize=8,
            weight='bold'
        )
        
        self.ax.plot(
            self.pursuer_pos[0],
            self.pursuer_pos[1],
            'o',
            color='blue',
            markersize=10,
            label='Pursuer (RL)'
        )
        
        self.ax.plot(
            self.intruder_pos[0],
            self.intruder_pos[1],
            'o',
            color='red',
            markersize=10,
            label='Intruder (RL)'
        )
        
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        
        plt.draw()
        plt.pause(0.01)
    
    def close(self):
        if hasattr(self, 'fig'):
            plt.close(self.fig)
        plt.ioff()


# ============================================================================
# TRAINING LOOP EXAMPLE - Simultaneous Learning
# ============================================================================

def train_multiagent(
    num_episodes=1000,
    pursuer_agent=None,  # Your RL agent for pursuer
    intruder_agent=None,  # Your RL agent for intruder
):
    """
    Example training loop showing simultaneous learning.
    You'll need to plug in your actual agent implementation.
    """
    env = MultiAgentInterception()
    
    for episode in range(num_episodes):
        # Reset environment - get observations for BOTH agents
        (pursuer_obs, intruder_obs), _ = env.reset()
        
        episode_reward_pursuer = 0
        episode_reward_intruder = 0
        done = False
        
        while not done:
            # BOTH agents select actions based on their observations
            pursuer_action = pursuer_agent.select_action(pursuer_obs)
            intruder_action = intruder_agent.select_action(intruder_obs)
            
            # Environment processes BOTH actions
            (next_pursuer_obs, next_intruder_obs), \
            (pursuer_reward, intruder_reward), \
            terminated, truncated, info = env.step(pursuer_action, intruder_action)
            
            done = terminated or truncated
            
            # BOTH agents store their transitions
            pursuer_agent.store_transition(
                pursuer_obs, pursuer_action, pursuer_reward, 
                next_pursuer_obs, done
            )
            intruder_agent.store_transition(
                intruder_obs, intruder_action, intruder_reward, 
                next_intruder_obs, done
            )
            
            # Update observations
            pursuer_obs = next_pursuer_obs
            intruder_obs = next_intruder_obs
            
            episode_reward_pursuer += pursuer_reward
            episode_reward_intruder += intruder_reward
        
        # BOTH agents update their policies (SIMULTANEOUS LEARNING)
        pursuer_agent.update()
        intruder_agent.update()
        
        if episode % 100 == 0:
            print(f"Episode {episode}")
            print(f"  Pursuer Reward: {episode_reward_pursuer:.2f}")
            print(f"  Intruder Reward: {episode_reward_intruder:.2f}")
            print(f"  Result: {info.get('reason', 'timeout')}")
            print("-" * 50)


# ============================================================================
# KEY CHANGES SUMMARY
# ============================================================================
"""
WHAT CHANGED FROM SINGLE-AGENT TO MULTI-AGENT:

1. REMOVED _get_intruder_action() 
   - Intruder is no longer scripted
   - Intruder controlled by RL agent now

2. step() NOW ACCEPTS TWO ACTIONS
   - step(pursuer_action, intruder_action)
   - Both agents act simultaneously

3. RETURNS TWO OBSERVATIONS
   - (pursuer_obs, intruder_obs)
   - Each sees world from their perspective

4. RETURNS TWO REWARDS (ZERO-SUM)
   - (pursuer_reward, intruder_reward)
   - intruder_reward = -pursuer_reward

5. TRAINING LOOP
   - Create TWO agent instances
   - Both select actions each step
   - Both store transitions each step
   - Both update policies after episode

HOW SIMULTANEOUS LEARNING WORKS:

Episode 1:
  - Pursuer is bad, Intruder is bad
  - Pursuer learns: "move toward intruder"
  - Intruder learns: "move toward target"
  
Episode 100:
  - Pursuer is getting better at chasing
  - Intruder starts learning: "avoid pursuer"
  
Episode 500:
  - Pursuer learns: "predict intruder's evasion"
  - Intruder learns: "fake out pursuer"
  
Episode 1000+:
  - Both converge to Nash equilibrium
  - Sophisticated pursuit-evasion strategies emerge

The key insight: Even though rewards are opposite, BOTH agents learn 
from the SAME episode but draw OPPOSITE conclusions about what worked!
"""