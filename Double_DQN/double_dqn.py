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
from Default_DQN import environment_setup, Agent, zipExperience, preprocess_observation_grayscale, plot_training, save_model_weights

class Double_DQN_Agent(Agent):
    def learn(self):
        if len(self.replayBuffer) < self.batch_size:
            return

        batch = self.replayBuffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zipExperience(batch)
        states = states.to(self.device, dtype=torch.float32) / 255.0
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device, dtype=torch.float32) / 255.0
        dones = dones.to(self.device)

        q_values = self.q_network(states)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad(): 
            next_q_values = self.q_network(next_states) # THE ONLY CHANGE FOR DOUBLE DQN
            max_next_q = next_q_values.max(dim=1)[0]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = F.smooth_l1_loss(current_q, target_q)

        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

        self.learn_steps += 1
        if self.learn_steps % 1000 == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())


def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)

    observation, info = env.reset()

    agent = Double_DQN_Agent(env.action_space.n)
    episode = 1
    
    max_training_steps = 10000
    total_reward = 0
    done = False

    history = {"steps": [], "score": []}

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
            history["steps"].append(agent.environment_steps)
            history["score"].append(total_reward)
            print(f"Episode {episode} Reward: {total_reward:.2f}")
            episode += 1
            total_reward = 0
            done = False

        if step % (max_training_steps / 10) == 0: 
            print(f"Step: {step}")
            
    env.close()
    
    return history, agent, max_training_steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "Double_DQN") #use name of local folder ie "DQN"
    plot_training(history=history, folder="Double_DQN", steps=steps, window=2)
    
    
    
