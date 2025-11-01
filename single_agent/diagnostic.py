import numpy as np
from interception_env import Interception

env = Interception()

print("=" * 60)
print("ENVIRONMENT DIAGNOSTICS")
print("=" * 60)

print("\n1. OBSERVATION SPACE:")
print(f"   Shape: {env.observation_space.shape}")
print(f"   Low: {env.observation_space.low}")
print(f"   High: {env.observation_space.high}")

print("\n2. ACTION SPACE:")
print(f"   Shape: {env.action_space.shape}")
print(f"   Low: {env.action_space.low}")
print(f"   High: {env.action_space.high}")

print("\n3. SAMPLE EPISODE (Random Actions):")
obs, _ = env.reset()
print(f"   Initial obs: {obs}")
print(f"   Pursuer pos: {obs[0:2]}, vel: {obs[2:4]}")
print(f"   Intruder pos: {obs[4:6]}, vel: {obs[6:8]}")

total_reward = 0
for step in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    
    if step < 5 or step % 20 == 0:
        dist = np.linalg.norm(obs[0:2] - obs[4:6])
        print(f"   Step {step}: reward={reward:.4f}, dist={dist:.1f}")
    
    if terminated or truncated:
        print(f"   Episode ended at step {step}: {info}")
        break

print(f"   Total reward: {total_reward:.2f}")

print("\n4. REWARD COMPONENT ANALYSIS:")
env.reset()
env.pursuer_pos = np.array([0.0, 0.0])
env.intruder_pos = np.array([100.0, 0.0])
env.pursuer_vel = np.array([10.0, 0.0])
env.intruder_vel = np.array([0.0, 0.0])
env.previous_distance = np.linalg.norm(env.pursuer_pos - env.intruder_pos)

action = np.array([0.0, 0.0])
obs, reward, _, _, _ = env.step(action)
print(f"   At distance 100: reward = {reward:.4f}")

env.pursuer_pos = np.array([0.0, 0.0])
env.intruder_pos = np.array([50.0, 0.0])
env.previous_distance = np.linalg.norm(env.pursuer_pos - env.intruder_pos)
obs, reward, _, _, _ = env.step(action)
print(f"   At distance 50: reward = {reward:.4f}")

env.pursuer_pos = np.array([0.0, 0.0])
env.intruder_pos = np.array([10.0, 0.0])
env.previous_distance = np.linalg.norm(env.pursuer_pos - env.intruder_pos)
obs, reward, _, _, _ = env.step(action)
print(f"   At distance 10: reward = {reward:.4f}")

print("\n5. TESTING IF ACTIONS AFFECT PURSUER:")
obs, _ = env.reset()
initial_pos = obs[0:2].copy()
initial_vel = obs[2:4].copy()

print(f"   Initial: pos={initial_pos}, vel={initial_vel}")

action = np.array([100.0, 0.0])
for i in range(10):
    obs, reward, _, _, _ = env.step(action)

final_pos = obs[0:2].copy()
final_vel = obs[2:4].copy()
print(f"   After 10 steps with action=[100,0]:")
print(f"   Final: pos={final_pos}, vel={final_vel}")
print(f"   Position changed: {np.linalg.norm(final_pos - initial_pos):.2f}")
print(f"   Velocity changed: {np.linalg.norm(final_vel - initial_vel):.2f}")

print("\n6. CHECKING RELATIVE OBSERVATIONS:")
obs, _ = env.reset()

to_intruder = obs[4:6] - obs[0:2]
dist = np.linalg.norm(to_intruder)
print(f"   Distance to intruder: {dist:.1f}")
print(f"   Direction to intruder: {to_intruder/dist}")
print(f"   Pursuer velocity: {obs[2:4]}")
alignment = np.dot(obs[2:4], to_intruder) / (np.linalg.norm(obs[2:4]) * dist + 1e-6)
print(f"   Velocity alignment with intruder: {alignment:.3f}")

env.close()