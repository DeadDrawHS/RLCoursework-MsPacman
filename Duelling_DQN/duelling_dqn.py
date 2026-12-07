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
from Default_DQN import environment_setup, Agent, zipExperience, ReplayBuffer, preprocess_observation_grayscale, plot_grouped_rewards, save_model_weights



class Duelling_DQN(nn.Module):
    def __init__(self, action_size):
            super().__init__()
    
            self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
            self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
    
            self.fc1 = nn.Linear(64 * 7 * 7, 512) # After Conv Layers, split into two networks 
            self.value_stream = nn.Sequential( # output single value for a state
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, 1),
            )
            
            self.action_advantage_stream = nn.Sequential( #output advantage scores for each action in state
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, action_size)
            )
            
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        values = self.value_stream(x)
        advantages = self.action_advantage_stream(x)

        q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True)) #joining back value and advantage stream 

        return q_values


class Duelling_DQN_Agent(Agent):
    def __init__(self, action_size):
        self.replayBuffer = ReplayBuffer(5000)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = Duelling_DQN(action_size).to(self.device)
        self.target_network = Duelling_DQN(action_size).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)
        self.batch_size = 32
        self.gamma = 0.99

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_steps = 100_000
        self.epsilon_decay_beta = 0.99999
        self.environment_steps = 0

        self.learn_steps = 0
        self.action_size = action_size




def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)

    observation, info = env.reset()

    agent = Duelling_DQN_Agent(env.action_space.n)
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
    rewards, agent, episode = main()
    save_model_weights(agent, episode, "Duelling_DQN") #use name of local folder ie "DQN"
    plot_grouped_rewards(rewards, 2, episode, "Duelling_DQN") 
