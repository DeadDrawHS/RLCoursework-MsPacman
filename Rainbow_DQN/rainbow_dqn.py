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
from Duelling_DQN.duelling_dqn import Duelling_DQN
from Noisy_DQN.noisy_main import NoisyLinear


class Rainbow_DQN(nn.Module):
    def __init__(self, action_size):
        super().__init__()

        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.fc1 = NoisyLinear(64 * 7 * 7, 512) # DUELLING DQN CHANGE + NOISY_DQN CHANGE
        self.noisy_value_stream = NoisyLinear(512, 512)
        self.noisy_action_advantage_stream = NoisyLinear(512, 512)
        self.value_stream = nn.Sequential( # output single value for a state
            self.noisy_value_stream,
            nn.ReLU(),
            nn.Linear(512, 1),
        )
        
        self.action_advantage_stream = nn.Sequential( #output advantage scores for each action in state
            self.noisy_action_advantage_stream,
            nn.ReLU(),
            nn.Linear(512, action_size)
        )

    def reset_noise(self):
        self.fc1.reset_noise()
        self.noisy_value_stream.reset_noise()
        self.noisy_action_advantage_stream.reset_noise()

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

    def mean_sigma(self):                                            # monitoring purposes purely: average |sigma| across all noise
        sigmas = [self.fc1.weight_sigma, self.noisy_value_stream.weight_sigma, self.noisy_action_advantage_stream.weight_sigma]      # sigma weights
        return torch.cat([s.abs().flatten() for s in sigmas]).mean().item()  # the net "turning down" its own exploration

#TODO INTEGRATE DISTRIBUTIONAL AND PER INTO THIS AGENT (currently 4/6 methods used)
class Rainbow_DQN_Agent(Agent):
    def __init__(self,action_size):
        super().__init__(action_size)

        self.q_network = Rainbow_DQN(action_size).to(self.device)
        self.target_network = Rainbow_DQN(action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        # self.target_network.eval()  #Target Network left in train mode, so that still learns to generate noise for TD estimation
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)
        #N_STEP CHANGE
        self.n_step = 3 # how many experiences to learn from
        self.n_step_buffer = deque(maxlen=self.n_step)
        #NOISY 
        self.exploration_type = "mean_sigma"
    #N_STEP
    def zipExperience(self, batch):
        states, actions, rewards, next_states, dones, discounts = zip(*batch)
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.stack(next_states)
        dones = torch.tensor(dones, dtype=torch.float32)
        discounts = torch.tensor(discounts, dtype=torch.float32)
        return states, actions, rewards, next_states, dones, discounts
    #NOISY
    def choose_action(self, state):
            # Noisy DQN ALWAYS takes the argmax - the noise in fc1/fc2 provides the exploration.
            with torch.no_grad():
                state = state.unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
                q_values = self.q_network(state)
                return torch.argmax(q_values, dim=1).item()
            
    def learn(self):
        if len(self.replayBuffer) < self.batch_size:
            return

        batch = self.replayBuffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, discounts = self.zipExperience(batch)
        states = states.to(self.device, dtype=torch.float32) / 255.0
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device, dtype=torch.float32) / 255.0
        dones = dones.to(self.device)
        discounts = discounts.to(self.device) #N_STEP 

        q_values = self.q_network(states)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.q_network(next_states) # THE ONLY CHANGE FOR DOUBLE DQN
            next_actions = next_q_values.argmax(dim=1)
            target_q_values = self.target_network(next_states)

            max_next_q = target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards + discounts * max_next_q * (1 - dones) #N_STEP

        loss = F.smooth_l1_loss(current_q, target_q)
        self.loss_log.append(loss.item())
        self.q_log.append(q_values.detach().max(dim=1)[0].mean().item())
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

        self.learn_steps += 1
        if self.learn_steps % self.C == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        #NOISY
        self.q_network.reset_noise()                                 # fresh noise for the next action + next update
        self.target_network.reset_noise()                            # independent noise for the target network
    #N_STEP
    def remember(self, obs, action, reward, next_obs, done):
        self.n_step_buffer.append(
            (obs, action, reward, next_obs, done)
        )

        if len(self.n_step_buffer) >= self.n_step:
            experience = self.get_n_step_experience() 
            self.replayBuffer.add(experience)
            self.n_step_buffer.popleft()    # remove oldest experience
        if done:
            while self.n_step_buffer:
                experience = self.get_n_step_experience()
                self.replayBuffer.add(experience)
                self.n_step_buffer.popleft()

    def update_epsilon(self):
        # nothing to decay. Still count steps so environment_steps stays useful for logging.
        self.environment_steps += 1

    def get_n_step_experience(self):
        buffer = list(self.n_step_buffer)

        obs, action, _, _, _ = buffer[0]
        reward, next_obs, done = 0.0, None, False
        steps = 0

        for i in range(min(self.n_step, len(buffer))):
            _, _, r, next_o, d = buffer[i]
            reward += (self.gamma ** i) * r
            next_obs = next_o
            done = d
            steps += 1
            if done:
                break
        discount = self.gamma ** steps
        return obs, action, reward, next_obs, done, discount

def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)
    agent = Rainbow_DQN_Agent(env.action_space.n)

    history, agent, steps = agent.train_model(agent, env, steps=10000)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Rainbow_DQN") #use name of local folder ie "DQN"
    save_training_history(history, "Rainbow_DQN", steps)
    # plot_training(history=history, folder="Rainbow_DQN", steps=steps, window=2)
    plot_training_detailed(history=history, folder="Rainbow_DQN", steps=steps, exploration_type="mean_sigma", window=2)