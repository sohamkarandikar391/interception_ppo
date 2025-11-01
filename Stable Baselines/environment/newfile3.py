import matplotlib.pyplot as plt
from interception_env import Interception 

env = Interception()
obs, info = env.reset()

env.render()
env.setup_keyboard_control()

for i in range(1000):
    if not plt.get_fignums():
        print("Plot closed.")
        break
        
    action = env.get_keyboard_action()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    
    if terminated or truncated:
        print(f"Episode ended at step {i}")
        print(f"Reason: {info.get('reason', 'max steps reached')}")
        print(f"Final reward: {reward:.2f}")
        obs, info = env.reset()

env.close()