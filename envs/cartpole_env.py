import os
import gymnasium as gym
from stable_baselines3 import PPO

MODEL_PATH = "ppo_cartpole"

env = gym.make("CartPole-v1")

if os.path.exists(MODEL_PATH + ".zip"):
    print("Loading existing model...")
    model = PPO.load(MODEL_PATH, env=env)
else:
    print("Creating new model...")
    model = PPO("MlpPolicy", env, verbose=1)

# Train (you can adjust timesteps each run)
model.learn(total_timesteps=10000)

# Save after training
model.save(MODEL_PATH)

# Run the trained agent
obs, info = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

env.close()
