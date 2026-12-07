import sys
import os

# ALLOWS IMPORTING FROM Default_DQN FILE 
HERE = os.path.dirname(os.path.abspath(__file__))               
sys.path.insert(0, os.path.join(HERE, ".."))

import random
from collections import deque
import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.nn.functional as F
from customEnvironment import PacmanRewardWrapper
from Default_DQN import ReplayBuffer, DQN, Agent, zipExperience, preprocess_observation_grayscale, plot_grouped_rewards


def main():
    env = gym.make(
        "ALE/MsPacman-v5",   # different environments are: "ALE/MsPacman-v5", "ALE/Pacman-v5", "MsPacmanNoFrameskip-v4", "MsPacman-v4", "MsPacmanNoFrameskip-v0", "MsPacman-v0"
        render_mode="rgb_array", #"human" or "rgb_array" human is for rendering the game, rgb_array is for getting the frames as numpy arrays
        mode=2,
        difficulty=0,
        obs_type="grayscale",
        frameskip = 4
    )
    
    # env = gym.wrappers.RecordVideo(
    #   env,
    #   video_folder="Double_DQN/Evidence/Videos",
    #   episode_trigger=lambda episode_id: episode_id % 10 == 0,
    #   name_prefix="pacman-video"
    # )
    
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.FrameStackObservation(
        env,
        stack_size=4
    )

    observation, info = env.reset()

    agent = Agent(env.action_space.n)
    episode = 1
    
    max_training_steps = 10000
    rewards = []
    total_reward = 0
    done = False

    for step in range(max_training_steps):
        
        state = preprocess_observation_grayscale(observation)
        action = agent.choose_action(state)

        next_observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        next_state = preprocess_observation_grayscale(next_observation)
        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        agent.learn()

        observation = next_observation
        total_reward += reward
        agent.update_epsilon()

        if done:
            
            observation, info = env.reset()
            rewards.append(total_reward)
            print(f"Episode {episode} Reward: {total_reward:.2f}")
            episode += 1
            total_reward = 0
            done = False

        if step % (max_training_steps / 10) == 0: 
            print(f"Step: {step}")
            
    env.close()
    
    return rewards, agent, episode


if __name__ == "__main__":
    import os
    rewards, agent, episode = main()
    import matplotlib.pyplot as plt
    PATH = f"Double_DQN/Model_Weights/Double_DQN_{episode}_Episodes.pth"
    os.makedirs("Double_DQN/Model_Weights", exist_ok=True)
    torch.save(agent.q_network.state_dict(), PATH)
    print("Model Weights Saved")
    plot_grouped_rewards(rewards, 2, episode, "Double_DQN") 
    
    
