import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
for import_path in (str(PROJECT_ROOT), str(PPO_DIR)):
    if import_path in sys.path:
        sys.path.remove(import_path)
sys.path[:0] = [str(PROJECT_ROOT), str(PPO_DIR)]

import torch
import gymnasium as gym
import numpy as np
from agent import Agent
from plotting import plot_training
import matplotlib.pyplot as plt
from customEnvironment import PacmanRewardWrapper

from collections import deque

import ale_py
import torch.nn as nn
import torch.nn.functional as F

import os
import matplotlib
matplotlib.use("Agg")

render_mode = "rgb_array"  # use "rgb_array" for headless / training or "human"
env = gym.make(
    "ALE/MsPacman-v5",
    render_mode= render_mode,
    mode = 2,
    difficulty = 0,
    frameskip =1
)

env = gym.wrappers.AtariPreprocessing(
        env,
        grayscale_obs=True,
        frame_skip=4,
        screen_size=84,
        #terminal_on_life_loss=False,
    ) 

env = PacmanRewardWrapper(
    env,
    death_penalty=-2,
    time_penalty=0,
    max_deaths=3,
)

if render_mode == "rgb_array":
    env = gym.wrappers.RecordVideo(
      env,
      video_folder="PPO/Evidence/Videos",
      episode_trigger=lambda episode_id: episode_id % 50 == 0,
      name_prefix="pacman_ppo",
    )
    
env = gym.wrappers.FrameStackObservation(env, 4)


total_reward = 0.0

agent = Agent(env)

times = []
rewards = []
episodes = 500
current_episode = 0
total_steps = 0



rollout_steps = 0

def preprocess_observation(obs):
    state = torch.tensor(obs, dtype=torch.float32)
    #state = state.permute(0, 3, 1, 2)
    #state = state.reshape(112, 84, 84)
    state = state.unsqueeze(0)
    return state / 255.0
  
history = {
    "episode_steps": [],
    "episode_rewards": [],
    "episode_lengths": [],
    "update_steps": [],
    "policy_loss": [],
    "value_loss": [],
    "entropy": []
}
current_episode = 0

#for episode in range(episodes):
while agent.environment_steps < 1_000_000:
    obs, info = env.reset()
    previous_deaths = 0
    total_reward = 0
    current_episode += 1    
    while True:
        state = preprocess_observation(obs)

        action, log_prob, state_value = agent.choose_action(state)

        next_obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward

        life_lost = info["deaths"] > previous_deaths
        previous_deaths = info["deaths"]
        training_reward = -5 if life_lost else np.sign(reward)
        total_steps += 1

        done = terminated or truncated

        next_state = preprocess_observation(next_obs)
        
        next_state_value = 0.0 if terminated else agent.get_value(next_state)

        agent.remember(
            state.squeeze(0),
            action,
            training_reward,
            terminated,
            truncated,
            log_prob,
            state_value,
            next_state_value
        )
        
        rollout_steps += 1
        if rollout_steps >= 2048:
            previous_updates = len(agent.policy_log)
            rollout_steps = 0
            agent.learn()
        
            
            if len(agent.policy_log) > previous_updates:
              history["update_steps"].append(total_steps)
              history["policy_loss"].append(agent.policy_log[-1])
              history["value_loss"].append(agent.value_log[-1])
              history["entropy"].append(agent.entropy_log[-1])

        obs = next_obs
        total_reward += reward

        if done:
            break
    
    
    print(f"Episode {current_episode}: {total_reward:.2f}")
    
    history["episode_steps"].append(total_steps)
    history["episode_rewards"].append(total_reward)
    
    total_reward = 0.0

    if current_episode % 20 == 0:
        plot_training(history, path="PPO/Evidence/Plots/training_progress.png", window=20)
            
if len(agent.rolloutBuffer) > 0:
    previous_updates = len(agent.policy_log)
    agent.learn()
    if len(agent.policy_log) > previous_updates:
        history["update_steps"].append(total_steps)
        history["policy_loss"].append(agent.policy_log[-1])
        history["value_loss"].append(agent.value_log[-1])
        history["entropy"].append(agent.entropy_log[-1])
env.close()

plot_training(history, path="PPO/Evidence/Plots/training_progress.png", window=20)