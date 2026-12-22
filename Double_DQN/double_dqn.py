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

class Double_DQN_Agent(Agent):
    def learn(self):
        if len(self.replayBuffer) < self.batch_size:
            return

        batch = self.replayBuffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = self.zipExperience(batch)
        states = states.to(self.device, dtype=torch.float32) / 255.0
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device, dtype=torch.float32) / 255.0
        dones = dones.to(self.device)

        q_values = self.q_network(states)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad(): 
            next_q_values = self.q_network(next_states) 
            #DOUBLE DQN CHANGE
            next_actions = next_q_values.argmax(dim=1)
            target_q_values = self.target_network(next_states)
            #Uses q_network chooses action, then evaluated with target_q_values
            max_next_q = target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1) 
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = F.smooth_l1_loss(current_q, target_q)
        self.loss_log.append(loss.item())
        self.q_log.append(q_values.detach().max(dim=1)[0].mean().item())
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

        self.learn_steps += 1
        if self.learn_steps % self.C == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())


def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)
    agent = Double_DQN_Agent(env.action_space.n)

    history, agent, steps = agent.train_model(agent, env, steps=500000)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Double_DQN") #use name of local folder ie "DQN"
    save_training_history(history, "Double_DQN", steps)
    # plot_training(history=history, folder="Double_DQN", steps=steps, window=20)
    plot_training_detailed(history=history, folder="Double_DQN", steps=steps, window=20)
    
    
    
