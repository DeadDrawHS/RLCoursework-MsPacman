import sys
import os

# ALLOWS IMPORTING FROM Default_DQN FILE 
HERE = os.path.dirname(os.path.abspath(__file__))               
sys.path.insert(0, os.path.join(HERE, ".."))

import math
import os
import sys
from collections import deque
import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.nn.functional as F


from Default_DQN import environment_setup, Agent, plot_training, save_model_weights, save_training_history
from customEnvironment import PacmanRewardWrapper                  

gym.register_envs(ale_py)


class NoisyLinear(nn.Module):

    def __init__(self, in_features, out_features, sigma_0=0.5): # following the original paper [1]
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_0 = sigma_0

        # Learnable means: play the role of nn.Linear's normal weight/bias
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))

        # Learnable noise scales: how much randomness each weight gets
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        # Noise samples: register_buffer = moves with .to(device) and is saved in state_dict, but is NOT a parameter, so the optimiser never touches it
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_features)                    # paper's init: mu ~ U[-1/sqrt(p), 1/sqrt(p)]
        self.weight_mu.data.uniform_(-bound, bound)
        self.bias_mu.data.uniform_(-bound, bound)
        self.weight_sigma.data.fill_(self.sigma_0 / math.sqrt(self.in_features))   # sigma = sigma_0 / sqrt(p)
        self.bias_sigma.data.fill_(self.sigma_0 / math.sqrt(self.in_features))

    def _scaled_noise(self, size):
        x = torch.randn(size, device=self.weight_mu.device)          # standard normal samples
        return x.sign() * x.abs().sqrt()                             # f(x) = sign(x) * sqrt(|x|), from the paper

    def reset_noise(self):
        eps_in = self._scaled_noise(self.in_features)                # one noise vector per input dimension, one per output dimension, then outer product to get a full noise matrix
        eps_out = self._scaled_noise(self.out_features)
        self.weight_epsilon.copy_(torch.outer(eps_out, eps_in))      # (out x in) matrix from two vectors -> cheap
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x):
        if self.training:                                            # .train() mode -> noisy weights (explore)
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:                                                        # .eval() mode -> mean weights only (no noise),
            weight = self.weight_mu                                  #   use this for clean evaluation runs
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class NoisyDQN(nn.Module):

    def __init__(self, action_size):
        super().__init__()

        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)      #   (paper only makes the dense layers noisy)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.fc1 = NoisyLinear(64 * 7 * 7, 512)
        self.fc2 = NoisyLinear(512, action_size)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

    def reset_noise(self):
        self.fc1.reset_noise()
        self.fc2.reset_noise()

    def mean_sigma(self):                                            # monitoring purposes purely: average |sigma| across all noise
        sigmas = [self.fc1.weight_sigma, self.fc2.weight_sigma]      # sigma weights
        return torch.cat([s.abs().flatten() for s in sigmas]).mean().item()  # the net "turning down" its own exploration

class NoisyAgent(Agent):

    def __init__(self, action_size):
        super().__init__(action_size)

        self.q_network = NoisyDQN(action_size).to(self.device)       # noisy online network
        self.target_network = NoisyDQN(action_size).to(self.device)  # noisy target network
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.target_network.train()
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)  # rebuild: the old optimiser. Points at the old DQN's parameters. Same lr as DQN = fair test.

    def choose_action(self, state):
        # Noisy DQN ALWAYS takes the argmax - the noise in fc1/fc2 provides the exploration.
        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            q_values = self.q_network(state)
            return torch.argmax(q_values, dim=1).item()

    def count_step(self):
        # nothing to decay. Still count steps so environment_steps stays useful for logging.
        self.environment_steps += 1

    def learn(self):
        super().learn()
        self.q_network.reset_noise()                                 # fresh noise for the next action + next update
        self.target_network.reset_noise()
    
    def train_model(self, agent, env, steps):
        
            observation, info = env.reset()
            episode = 1
            max_training_steps = steps
            total_reward = 0
            done = False
    
            history = {"steps": [], "score": []}
            sigmas = []
    
            for step in range(max_training_steps):
                
                state = self.preprocess_observation_grayscale(observation)
                action = agent.choose_action(state)
    
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
    
                next_state = self.preprocess_observation_grayscale(next_observation)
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
                    # sigmas.append(agent.q_network.mean_sigma())  #Not tracking sigmas in this file
                    history["steps"].append(agent.environment_steps)
                    history["score"].append(total_reward)
                    print(f"Episode {episode} Reward: {total_reward:.2f}")
                    episode += 1
                    total_reward = 0
                    done = False
    
                if step % (max_training_steps / 10) == 0: 
                    print(f"Step: {step}")
                    
            env.close()
            
            return history, agent, max_training_steps                         # independent noise for the target network

def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)                    # SAME reward shaping as DQN

    agent = NoisyAgent(env.action_space.n)

    history, agent, steps = agent.train_model(agent, env, steps=10000)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Noisy_DQN") #use name of local folder ie "DQN"
    save_training_history(history, "Noisy_DQN", steps)
    plot_training(history=history, folder="Noisy_DQN", steps=steps, window=2)


# Reference:
# [1] https://arxiv.org/abs/1706.10295