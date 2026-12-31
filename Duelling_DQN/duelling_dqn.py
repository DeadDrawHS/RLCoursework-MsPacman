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
from Default_DQN import environment_setup, Agent, plot_training, plot_training_detailed, save_model_weights, save_training_history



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
        super().__init__(action_size)
        self.q_network = Duelling_DQN(action_size).to(self.device)
        self.target_network = Duelling_DQN(action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)



def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)
    agent = Duelling_DQN_Agent(env.action_space.n)
    
    history, agent, steps = agent.train_model(agent, env, steps=500000)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Duelling_DQN") #use name of local folder ie "DQN"
    save_training_history(history, "Duelling_DQN", steps)
    # plot_training(history, folder="Duelling_DQN", steps=steps, window=2)
    plot_training_detailed(history=history, folder="Duelling_DQN", steps=steps, window=20)
