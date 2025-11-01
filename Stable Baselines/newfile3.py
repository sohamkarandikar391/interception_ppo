#!/usr/bin/env python3

# FORCE UNBUFFERED OUTPUT - Put this at the very top
import sys
import os

# Method 1: Reconfigure stdout to be line-buffered
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(line_buffering=True)

# Method 2: Set environment variable programmatically
os.environ['PYTHONUNBUFFERED'] = '1'

# Method 3: Replace stdout with unbuffered version
class UnbufferedStdout:
    def __init__(self, stream):
        self.stream = stream
    def write(self, data):
        self.stream.write(data)
        self.stream.flush()
    def writelines(self, lines):
        self.stream.writelines(lines)
        self.stream.flush()
    def __getattr__(self, name):
        return getattr(self.stream, name)

sys.stdout = UnbufferedStdout(sys.stdout)

# Now your actual program
print("🚀 LUNAR LANDER TRAINING STARTED")
print("You should see this immediately!")

import gymnasium as gym
from stable_baselines3 import A2C
import time

print("📦 Imports completed")

print("🌍 Creating environment...")
env = gym.make("LunarLander-v3")
print("✅ Environment created successfully")

print("🔄 Resetting environment...")
obs = env.reset()
print("✅ Environment reset completed")

print("🤖 Creating A2C model...")
model = A2C("MlpPolicy", env, verbose=1)
print("✅ Model created successfully")

print("🎯 Starting training (5000 timesteps for quick test)...")
print("⏳ This will take about 30-60 seconds...")

# Training will show its own progress due to verbose=1
model.learn(total_timesteps=5000)

print("🎉 Training completed!")
print("🎬 Starting evaluation with rendering...")

env.close()

# Create rendering environment
render_env = gym.make("LunarLander-v3", render_mode="human")

episodes = 3
print(f"🎮 Running {episodes} test episodes")

for ep in range(episodes):
    print(f"🔥 Episode {ep + 1}/{episodes} starting...")
    obs, info = render_env.reset()
    terminated = False
    truncated = False
    total_reward = 0
    steps = 0
    
    while not terminated and not truncated:
        render_env.render()
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = render_env.step(action)
        total_reward += reward
        steps += 1
        
        # Print progress every 50 steps
        if steps % 50 == 0:
            print(f"   Step {steps}, Current reward: {total_reward:.1f}")
    
    print(f"✅ Episode {ep + 1} completed: {total_reward:.2f} reward in {steps} steps")

render_env.close()
print("🏁 All episodes completed!")
print("Program finished successfully")