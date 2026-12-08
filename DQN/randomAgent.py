import os
import sys
import random
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.nn.functional as F
from customEnvironment import PacmanRewardWrapper



def main():
    env = gym.make(
        "ALE/MsPacman-v5",   # different environments are: "ALE/MsPacman-v5", "ALE/Pacman-v5", "MsPacmanNoFrameskip-v4", "MsPacman-v4", "MsPacmanNoFrameskip-v0", "MsPacman-v0"
        render_mode="rgb_array", #"human" or "rgb_array" human is for rendering the game, rgb_array is for getting the frames as numpy arrays
        mode=2,
        difficulty=0
    )
    
    # env = gym.wrappers.RecordVideo(
    #   env,
    #   video_folder="DQN/Evidence/Videos",
    #   episode_trigger=lambda episode_id: episode_id % 10 == 0,
    #   name_prefix="pacman-video"
    # )
    
    env = PacmanRewardWrapper(env, -20, -0.01, 3)

    observation, info = env.reset()

    
    episodes = 100
    rewards = []

    for episode in range(episodes):
        observation, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            
            action = random.randrange(env.action_space.n)  # Random action selection

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            

            observation = next_observation
            total_reward += reward
            

        rewards.append(total_reward)
        print(f"Episode {episode}: {total_reward:.2f}")
        

    env.close()
    print(f"Mean Reward: {torch.mean(torch.tensor(rewards))}")
    return rewards



import os
rewards = main()
import matplotlib.pyplot as plt
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training Progress")
os.makedirs("DQN/Evidence/Plots", exist_ok=True)
plt.savefig("DQN/Evidence/Plots/random_agent_training_progress.png")
plt.show()
