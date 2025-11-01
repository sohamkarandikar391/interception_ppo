import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class Interception(gym.Env):

    def __init__(self, 
                boundary_size = 300,
                target_position = None,
                capture_radius = 10,
                target_radius = 30,
                interception_zone_radius = 100,
                dt = 0.01,
                max_accel = 1000,
                max_velocity = 50,
                initial_max_velocity = 5,
                max_steps = 10000,
                reward_catch = 100,
                reward_target_reached = -100,
                reward_pursuer_out = -1000,
                reward_intruder_out = 0,
                reward_per_step = -0.1,
                reward_closer = 1,
                reward_further = -1,
                k1 = 20,
                k2 = 1,
                max_intruder_accel = 500,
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
        self.k1 = k1
        self.k2 = k2
        self.max_intruder_accel = max_intruder_accel

        self.action_space = spaces.Box(
            low=-1*self.max_accel,
            high = self.max_accel,
            shape=(2,),
            dtype=np.float32
        )

        obs_bound = self.boundary_limit
        self.observation_space = spaces.Box(
            low=np.array([-obs_bound, -obs_bound, -self.max_velocity, -self.max_velocity, -obs_bound*2, -obs_bound*2, 
                          -self.max_velocity*2, -self.max_velocity*2], dtype=np.float32),
            high=np.array([obs_bound, obs_bound, self.max_velocity, self.max_velocity, obs_bound*2, obs_bound*2, 
                          self.max_velocity*2, self.max_velocity*2], dtype=np.float32),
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
        
        pursuer_dist = np.random.uniform(0, self.interception_zone_radius)
        pursuer_angle = np.random.uniform(0, 2*np.pi)

        self.pursuer_pos = self.target_position + np.array([
            pursuer_dist*np.cos(pursuer_angle),
            pursuer_dist*np.sin(pursuer_angle)
        ], dtype=np.float32)

        self.pursuer_vel = np.random.uniform(-self.initial_max_velocity, self.initial_max_velocity, size=2).astype(np.float32)
        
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

        observation = np.concatenate([
            self.pursuer_pos,
            self.pursuer_vel,
            self.intruder_pos - self.pursuer_pos,
            self.intruder_vel - self.pursuer_vel
        ]).astype(np.float32)

        return observation, {}

    def _get_intruder_action(self):
        to_target = self.target_position - self.intruder_pos
        dist_to_target = np.linalg.norm(to_target)

        from_pursuer = self.intruder_pos - self.pursuer_pos
        dist_from_pursuer = np.linalg.norm(from_pursuer)

        if dist_to_target < 1e-6:
            dir_to_target = np.zeros(2, dtype=np.float32)
        else:
            dir_to_target = to_target / dist_to_target
        
        if dist_from_pursuer < 1e-6:
            dir_from_pursuer = np.zeros(2, dtype=np.float32)
        else:
            dir_from_pursuer = from_pursuer / dist_from_pursuer

        desired_velocity = self.k1 * dir_to_target + self.k2 * dir_from_pursuer
        desired_speed = np.linalg.norm(desired_velocity)
        if desired_speed > self.max_velocity:
            desired_velocity = desired_velocity / desired_speed * self.max_velocity
        
        acceleration = (desired_velocity - self.intruder_vel) / self.dt
        
        accel_magnitude = np.linalg.norm(acceleration)
        if accel_magnitude > self.max_intruder_accel:
            acceleration = acceleration / accel_magnitude * self.max_intruder_accel
        
        return acceleration.astype(np.float32)

    def _update_dynamics(self, pursuer_accel, intruder_accel):
        self.pursuer_vel += pursuer_accel * self.dt
        pursuer_speed = np.linalg.norm(self.pursuer_vel)
        if pursuer_speed > self.max_velocity:
            self.pursuer_vel = self.pursuer_vel / pursuer_speed * self.max_velocity
        self.pursuer_pos += self.pursuer_vel * self.dt

        self.intruder_vel += intruder_accel * self.dt
        intruder_speed = np.linalg.norm(self.intruder_vel)
        if intruder_speed > self.max_velocity:
            self.intruder_vel = self.intruder_vel / intruder_speed * self.max_velocity
        self.intruder_pos += self.intruder_vel * self.dt
    
    def _check_termination(self):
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
    
    # def _calculate_reward(self):
    #     reward = self.reward_per_step
        
    #     dist_pursuer_intruder = np.linalg.norm(self.pursuer_pos - self.intruder_pos)
        
    #     # Reward for reducing distance to intruder
    #     if self.prev_dist is not None:
    #         distance_change = self.prev_dist - dist_pursuer_intruder
    #         reward += distance_change * self.reward_closer
        
    #     self.prev_dist = dist_pursuer_intruder
        
    #     # Calculate time to closest approach (TCA) for interception
    #     relative_pos = self.intruder_pos - self.pursuer_pos
    #     relative_vel = self.intruder_vel - self.pursuer_vel
    #     relative_speed_sq = np.dot(relative_vel, relative_vel)
        
    #     if relative_speed_sq > 1e-6:
    #         tca = -np.dot(relative_pos, relative_vel) / relative_speed_sq
    #         tca = max(0, tca)
            
    #         closest_approach_dist = np.linalg.norm(relative_pos + relative_vel * tca)
            
    #         # Reward being on collision course (small closest approach distance)
    #         interception_quality = max(0, 1.0 - closest_approach_dist / 100.0)
    #         reward += interception_quality * 0.5
        
    #     # Bonus for being close AND having low relative velocity (matching motion for intercept)
    #     if dist_pursuer_intruder < 50:
    #         relative_speed = np.linalg.norm(self.pursuer_vel - self.intruder_vel)
    #         if relative_speed < 10:
    #             proximity_bonus = (50 - dist_pursuer_intruder) / 50.0
    #             velocity_match_bonus = (10 - relative_speed) / 10.0
    #             reward += proximity_bonus * velocity_match_bonus * 2.0

    #     time_remaining_ratio = 1.0 - (self.current_step / self.max_steps)
    #     if dist_pursuer_intruder < 100:
    #         # If close to intruder, penalize wasting time
    #         reward -= (1.0 - time_remaining_ratio) * 0.1
            
    #     return reward

    # 
    
    def _calculate_reward(self):
        reward = self.reward_per_step
        
        dist_pursuer_intruder = np.linalg.norm(self.pursuer_pos - self.intruder_pos)
        
        if self.prev_dist is not None:
            distance_change = self.prev_dist - dist_pursuer_intruder
            
            if distance_change < 0:
                # Distance increasing - negative reward
                reward += distance_change 
            elif distance_change > 0:
                # Distance decreasing - check if pursuer is actively pursuing
                to_intruder = self.intruder_pos - self.pursuer_pos
                pursuer_speed = np.linalg.norm(self.pursuer_vel)
                
                if dist_pursuer_intruder > 1e-6 and pursuer_speed > 1e-6:
                    dir_to_intruder = to_intruder / dist_pursuer_intruder
                    dir_velocity = self.pursuer_vel / pursuer_speed
                    alignment = np.dot(dir_velocity, dir_to_intruder)
                    
                    proximity_reward = 20.0 * np.exp(-dist_pursuer_intruder / 100.0)
                    
                    if alignment > 0:
                        # Moving toward - positive reward
                        reward += proximity_reward * alignment
                    else:
                        # Moving away - negative reward
                        reward += proximity_reward * alignment  # Negative since alignment < 0
        
        # Penalty for excessive relative velocity when close
        # Rule: pursuer should be able to match intruder's trajectory within 2 seconds
        if dist_pursuer_intruder < 100:  # Only apply when reasonably close
            relative_vel = self.pursuer_vel - self.intruder_vel
            relative_speed = np.linalg.norm(relative_vel)
            
            # Calculate maximum safe relative velocity
            # Using max_accel and time_to_react (2 seconds)
            time_to_react = 0.02
            max_safe_relative_speed = self.max_accel * time_to_react
            
            # If relative speed exceeds safe threshold, penalize
            if relative_speed > max_safe_relative_speed:
                excess_speed = relative_speed - max_safe_relative_speed
                # Penalty scales with proximity (closer = more important to slow down)
                proximity_factor = (100 - dist_pursuer_intruder) / 100.0
                reward -= excess_speed * proximity_factor * 0.1
        
        self.prev_dist = dist_pursuer_intruder
        
        return reward

    def step(self, action):
        intruder_accel = self._get_intruder_action()
        
        self._update_dynamics(action, intruder_accel)
        
        terminated, termination_reward, reason = self._check_termination()
        
        if terminated:
            reward = termination_reward
        else:
            reward = self._calculate_reward()
        
        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        
        observation = np.concatenate([
            self.pursuer_pos,
            self.pursuer_vel,
            self.intruder_pos - self.pursuer_pos,
            self.intruder_vel - self.pursuer_vel
        ]).astype(np.float32)
        
        info = {"reason": reason} if terminated else {}
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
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
            label='Pursuer'
        )
        
        self.ax.plot(
            self.intruder_pos[0],
            self.intruder_pos[1],
            'o',
            color='red',
            markersize=10,
            label='Intruder'
        )
        
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        
        plt.draw()
        plt.pause(0.01)

    def setup_keyboard_control(self):
        self.current_action = np.array([0.0, 0.0], dtype=np.float32)
        self.accel_step = self.max_accel 
        
        def on_press(event):
            if event.key == ' ':
                self.current_action[:] = 0.0 
            elif event.key == 'r':
                self.reset()
                self.render()
                return 
            
            if event.key == 'up':
                self.current_action[1] = self.accel_step
            elif event.key == 'down':
                self.current_action[1] = -self.accel_step
            elif event.key == 'left':
                self.current_action[0] = -self.accel_step
            elif event.key == 'right':
                self.current_action[0] = self.accel_step

        def on_release(event):
            if event.key == 'up' and self.current_action[1] > 0:
                self.current_action[1] = 0.0
            elif event.key == 'down' and self.current_action[1] < 0:
                self.current_action[1] = 0.0
            elif event.key == 'left' and self.current_action[0] < 0:
                self.current_action[0] = 0.0
            elif event.key == 'right' and self.current_action[0] > 0:
                self.current_action[0] = 0.0

        self.fig.canvas.mpl_connect('key_press_event', on_press)
        self.fig.canvas.mpl_connect('key_release_event', on_release)
    
    def get_keyboard_action(self):
        return self.current_action.copy()
    
    def close(self):
        if hasattr(self, 'fig'):
            plt.close(self.fig)
        plt.ioff()