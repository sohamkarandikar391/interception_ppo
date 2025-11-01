import numpy as np
import matplotlib.pyplot as plt
from interception_env import Interception

env = Interception()

obs, info = env.reset()

for i in range(1000):
    action = np.random.uniform(-env.max_accel, env.max_accel, size=2).astype(np.float32)
    
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    
    if terminated or truncated:
        print(f"Episode ended at step {i}")
        print(f"Reason: {info.get('reason', 'max steps reached')}")
        print(f"Final reward: {reward:.2f}")
        obs, info = env.reset()
