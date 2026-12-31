import sys
import os
import time
from dataclasses import dataclass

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
from PER.prioritized_experience_replay import PrioritizedReplayBuffer


# All Rainbow parameters in one place
@dataclass
class Config:
    # Training
    training_steps: int = 500000
    batch_size: int = 32
    learning_rate: float = 1e-4
    gamma: float = 0.99
    target_update: int = 2_500      # in learning updates
    n_step: int = 3
    # PER
    buffer_size: int = 50000
    alpha: float = 0.6
    beta_start: float = 0.4
    # Distributional
    num_atoms: int = 51
    v_min: float = -100.0
    v_max: float = 1000.0
    # Noisy nets
    sigma_0: float = 0.5
    # Rewards
    death_penalty: float = -20
    time_penalty: float = -0.01
    max_deaths: int = 3


# Initialization 
# Inheritiing nn.Module gives parameters(), state_dict(), .to(device), etc
# The use of this is to provide the blueprint for a network, then the agent will keep a q network and a target network
# Distributional has additional parameters that needs to be included in the network
# PER has no additional parameters
class Rainbow_DQN(nn.Module):
    def __init__(self, action_size, config):
        super().__init__()
        self.action_size = action_size

        # DISTRIBUTIONAL DQN CHANGE
        self.num_atoms = config.num_atoms
        self.v_min = config.v_min
        self.v_max = config.v_max
        self.register_buffer("supports", torch.linspace(self.v_min, self.v_max, self.num_atoms)) # creates a tensor of num_atoms evenly spaced bins within vmin and vmax

        
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.fc1 = NoisyLinear(64 * 7 * 7, 512, config.sigma_0) # DUELLING DQN CHANGE + NOISY_DQN CHANGE
        self.noisy_value_stream = NoisyLinear(512, 512, config.sigma_0)
        self.noisy_action_advantage_stream = NoisyLinear(512, 512, config.sigma_0)
        self.value_stream = nn.Sequential( # output single value for a state
            self.noisy_value_stream,
            nn.ReLU(),

             # DISTRIBUTIONAL DQN CHANGE, the outputs of the networks need to be changed to output a distribution of returns instead of a single value
            # changed from 1 to num_atoms 
            nn.Linear(512, self.num_atoms), 
        )
        
        self.action_advantage_stream = nn.Sequential( 
            #output advantage scores for each action in state
            self.noisy_action_advantage_stream,
            nn.ReLU(),
            # changed from action size for distributional rl
            nn.Linear(512, self.num_atoms * self.action_size) 
        )

    # Now, because we have converted the network layers to distributionla, we need to convert between this and the normal q_values that our other functions use.

    def get_q_values(self, state):
        # This gets us the distributional state
        probabilities = self.forward(state) 
        # This gets us the expecetd q valu form that the other functions expect
        return (probabilities * self.supports.view(1,1,-1)).sum(dim=-1)
    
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
        # Changing the output to fit a probabilistic distribution of returns instead of a single value
        values = self.value_stream(x).view(-1, 1, self.num_atoms) # Output shape: (batch_size, 1, num_atoms) 
        # .view(-1) this asks pytorch to infer the batch size, it finds this out itself
        advantages = self.action_advantage_stream(x).view(-1, self.action_size, self.num_atoms) # Output shape: (batch_size, num_actions, num_atoms)

        logits = values + advantages - advantages.mean(dim=1, keepdim=True) # normalizing the advantages and squashing each column to a row value, so we have one column of values 
        probabilities = F.softmax(logits, dim=-1) 
               
        # q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True)) #joining back value and advantage stream 
        # changes to values, advantages, and logit will affect choose_aciton, learn
        return probabilities 

    def mean_sigma(self):                                            # monitoring purposes purely: average |sigma| across all noise
        sigmas = [self.fc1.weight_sigma, self.noisy_value_stream.weight_sigma, self.noisy_action_advantage_stream.weight_sigma]      # sigma weights
        return torch.cat([s.abs().flatten() for s in sigmas]).mean().item()  # the net "turning down" its own exploration

#TODO INTEGRATE DISTRIBUTIONAL AND PER INTO THIS AGENT (currently 4/6 methods used)
# This is the agent that we will be using, this is the actual agent with a tartget and a q_networ
class Rainbow_DQN_Agent(Agent):
    def __init__(self, action_size, config=None):
        super().__init__(action_size)
        self.config = config or Config()
        # override the values inherited from the base Agent
        self.batch_size = self.config.batch_size
        self.gamma = self.config.gamma
        self.C = self.config.target_update
        # Switch to MPS for my mac to run the training faster
        if torch.backends.mps.is_available():
            self.device = torch.device("mps") # base agent only checks for cuda atm
        
        # PER CHANGE
        self.replayBuffer = PrioritizedReplayBuffer(
            capacity=self.config.buffer_size,
            alpha=self.config.alpha,
            beta=self.config.beta_start,
            beta_increment_per_sample=(1.0 - self.config.beta_start) / self.config.training_steps,
        )

        self.q_network = Rainbow_DQN(action_size, self.config).to(self.device)
        self.target_network = Rainbow_DQN(action_size, self.config).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=self.config.learning_rate)
        #N_STEP CHANGE
        self.n_step = self.config.n_step # how many experiences to learn from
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
                # Use the get_q_values helper function to get the expected q values from the distributional network
                q_values = self.q_network.get_q_values(state) 
                return torch.argmax(q_values, dim=1).item()

    # Currently we are running on Float32 frames,changing to uint8 will make it must faster, this is just for testing purposes. 
    def preprocess_observation_grayscale(self, observation):
        return torch.tensor(observation, dtype=torch.uint8)


    def project_q_value_distribution(self, next_dist, rewards, dones, discounts, v_min, v_max):
        
        """
        We want to represent the q_value_distribution instead of a single number
        We do this through the support pillars
        Lower bins is a 2D tensor that holds the indices for each sample and atom
        example, a value = 10.3 will have a position, a lower bin(10) and a upper bin(11)
        lower and upper bins can have overlappiong values

        lower_mass and upper_mass are the probability calculations that we want 
        they are then plugged into projected_dist to give us our distribution or probabilities.
        """
        
        
        supports = self.q_network.supports
        # Added an additional dimension to shape match with tz, support_bins, delta_z
        rewards = rewards.unsqueeze(1).expand_as(next_dist)
        dones = dones.unsqueeze(1)
        discounts = discounts.unsqueeze(1)


        tz = torch.clamp(rewards + (1-dones) * discounts * supports.unsqueeze(0), v_min, v_max)
        delta_z = (v_max - v_min) / (self.q_network.num_atoms - 1)
        support_bins = (tz - v_min) / delta_z
        num_atoms = self.q_network.num_atoms
        lower_bins = support_bins.floor().long().clamp(0, num_atoms - 1)
        upper_bins = support_bins.ceil().long().clamp(0, num_atoms - 1)

    
        # upper has to be > 0 to not be negative, then lower == upper, then we shift lower bound left 
        lower_bins[(upper_bins > 0) & (lower_bins == upper_bins)] -= 1
        # if upper == lower, and lowerr isnt at num_atoms -1, shift upper bound by right 
        upper_bins[(lower_bins < (num_atoms - 1)) & (lower_bins == upper_bins)] += 1

        # Adding the target atoms probability back to the support probabilities
        lower_mass = next_dist * (upper_bins.to(support_bins.dtype) - support_bins)
        upper_mass = next_dist * (support_bins - lower_bins.to(support_bins.dtype))

        # Scatter_add(dim, index, value)
        # Here, we build projected_dist, which will add all the probabilities that we have gotten from our lower and upper bins
        projected_dist = torch.zeros_like(next_dist)
        projected_dist.scatter_add_(1, lower_bins, lower_mass)
        projected_dist.scatter_add_(1, upper_bins, upper_mass)
                                  
        return projected_dist
            
    def learn(self):
        if len(self.replayBuffer) < self.batch_size:
            return

        # Initilization
        batch, leaf_indices, weights = self.replayBuffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, discounts = self.zipExperience(batch)
        states = states.to(self.device, dtype=torch.float32) / 255.0
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device, dtype=torch.float32) / 255.0
        dones = dones.to(self.device)
        discounts = discounts.to(self.device) #N_STEP  

        # Changed the sampling to reflect Distributional
        weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        batch_idx = torch.arange(self.batch_size, device=self.device)

        # Distribution for the action actually taken: (batch, atoms)
        all_dist = self.q_network(states)
        pred_dist = all_dist[batch_idx, actions]

        with torch.no_grad():
            # DOUBLE: online net picks the action, target net evaluates it
            next_actions = self.q_network.get_q_values(next_states).argmax(dim=1)
            next_dist = self.target_network(next_states)[batch_idx, next_actions]
            # N_STEP + DISTRIBUTIONAL
            target_dist = self.project_q_value_distribution(
                next_dist, rewards, dones, discounts,
                self.q_network.v_min, self.q_network.v_max,
            )

        # One cross-entropy loss per sample, no mean yet
        losses = -(target_dist * torch.log(pred_dist + 1e-8)).sum(dim=1)
        loss = (weights * losses).mean()   # PER importance weights

        self.optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimiser.step()

        # LOGGING: keep the latest loss and mean predicted Q to print during training
        self.last_loss = loss.detach()
        self.last_q = (all_dist.detach() * self.q_network.supports).sum(dim=-1).max(dim=1)[0].mean()
        self.loss_log.append(self.last_loss.item())
        self.q_log.append(self.last_q.item())

        # PER: the per-sample loss replaces the TD error as the priority
        self.replayBuffer.update_priorities(leaf_indices, losses.detach().cpu().numpy())
         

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
            self.replayBuffer.add(*experience)
            self.n_step_buffer.popleft()    # remove oldest experience
        if done:
            while self.n_step_buffer:
                experience = self.get_n_step_experience()
                self.replayBuffer.add(*experience)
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

    # LOGGING: same loop as Agent.train_model, with more information printed
    def train_model(self, agent, env, steps):
        observation, info = env.reset()
        history = {"steps": [], "score": [], "loss": [], "q": [], "mean_sigma": []}
        episode = 1
        episode_steps = 0
        total_reward = 0
        raw_score = 0
        start = time.time()

        print(f"Training for {steps} steps on {self.device}")

        for step in range(1, steps + 1):
            state = self.preprocess_observation_grayscale(observation)
            action = agent.choose_action(state)

            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            next_state = self.preprocess_observation_grayscale(observation)
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
            agent.update_epsilon()

            total_reward += reward
            raw_score += info.get("raw_reward", reward)
            episode_steps += 1

            # Progress report every 500 steps
            if step % 500 == 0 or step == steps:
                speed = step / (time.time() - start)
                message = (f"  Step {step}/{steps} | {speed:.0f} steps/s | "
                           f"~{(steps - step) / speed / 60:.1f} min left | "
                           f"Buffer {len(self.replayBuffer)} | Beta {self.replayBuffer.beta:.2f}")
                if self.learn_steps > 0:
                    message += f" | Loss {self.last_loss.item():.3f} | Mean Q {self.last_q.item():.1f}"
                print(message)

            if done:
                history["steps"].append(agent.environment_steps)
                history["score"].append(total_reward)
                history["loss"].append(sum(self.loss_log) / len(self.loss_log) if self.loss_log else float("nan"))
                history["q"].append(sum(self.q_log) / len(self.q_log) if self.q_log else float("nan"))
                history["mean_sigma"].append(agent.q_network.mean_sigma())
                self.loss_log.clear()
                self.q_log.clear()
                recent = history["score"][-10:]
                print(f"Episode {episode} | Length {episode_steps} steps | "
                      f"Game score {raw_score:.0f} | Reward {total_reward:.2f} | "
                      f"Last {len(recent)} avg {sum(recent) / len(recent):.2f}")
                observation, info = env.reset()
                episode += 1
                episode_steps = 0
                total_reward = 0
                raw_score = 0

        env.close()
        return history, agent, steps

def main():
    config = Config()
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, config.death_penalty, config.time_penalty, config.max_deaths)
    agent = Rainbow_DQN_Agent(env.action_space.n, config)

    history, agent, steps = agent.train_model(agent, env, steps=config.training_steps)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Rainbow_DQN") #use name of local folder ie "DQN"
    save_training_history(history, "Rainbow_DQN", steps)
    # plot_training(history=history, folder="Rainbow_DQN", steps=steps, window=2)
    plot_training_detailed(history=history, folder="Rainbow_DQN", steps=steps, exploration_type="mean_sigma", window=20)