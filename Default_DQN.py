import random
from collections import deque

import numpy as np
import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt
import json
import os


def environment_setup(return_videos, folder_name = None):
    env = gym.make(
            "ALE/MsPacman-v5",   # different environments are: "ALE/MsPacman-v5", "ALE/Pacman-v5", "MsPacmanNoFrameskip-v4", "MsPacman-v4", "MsPacmanNoFrameskip-v0", "MsPacman-v0"
            render_mode="rgb_array", #"human" or "rgb_array" human is for rendering the game, rgb_array is for getting the frames as numpy arrays
            mode=2,
            difficulty=0,
            obs_type="grayscale",
            frameskip = 4
        )

    if return_videos and folder_name is not None:    
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=f"{folder_name}/Evidence/Videos",
            episode_trigger=lambda episode_id: episode_id % 10 == 0,
            name_prefix="pacman-video"
        )
    
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.FrameStackObservation(
        env,
        stack_size=4
    )

    return env

class ReplayBuffer:

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, experience):
        self.memory.append(experience)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class DQN(nn.Module):

    def __init__(self, action_size):
        super().__init__()

        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, action_size)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

class Agent:

    def __init__(self, action_size):
        self.replayBuffer = ReplayBuffer(50000) # 5000 too low
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DQN(action_size).to(self.device) #set to train mode by default
        self.target_network = DQN(action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval() #Target network is not being trained, just copies state dict from q network. 
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)

        self.batch_size = 32
        self.C = 2500 # number of steps before target network matches q
        self.gamma = 0.99 #Discount factor for next state reward
        self.exploration_type = "epsilon"
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_steps = 100_000 # Not used currently
        self.epsilon_decay_beta = 0.99999
        self.environment_steps = 0

        self.learn_steps = 0
        self.action_size = action_size
        self.loss_log = []
        self.q_log = []

    def choose_action(self, state):
        if random.random() > self.epsilon:
            with torch.no_grad():
                state = state.unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
                q_values = self.q_network(state)
                return torch.argmax(q_values, dim=1).item()
        else:
            return random.randrange(self.action_size)

    def update_epsilon(self): #Changed to Exponential Epsilon Decay
        self.environment_steps += 1
        self.epsilon = max(self.epsilon_min, self.epsilon_decay_beta ** self.environment_steps)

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
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(dim=1)[0]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = F.smooth_l1_loss(current_q, target_q)
        self.loss_log.append(loss.item())
        self.q_log.append(q_values.detach().max(dim=1)[0].mean().item())
        self.optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10)
        self.optimiser.step()

        self.learn_steps += 1
        if self.learn_steps % self.C == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def remember(self, obs, action, reward, next_obs, done):
        experience = [obs, action, reward, next_obs, done]
        self.replayBuffer.add(experience)

    def zipExperience(self, batch):
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.stack(next_states)
        dones = torch.tensor(dones, dtype=torch.float32)
        return states, actions, rewards, next_states, dones


    def preprocess_observation_grayscale(self, observation):
        state = torch.as_tensor(observation, dtype=torch.float32)
        return state

    def train_model(self, agent, env, steps):
    
        observation, info = env.reset()
        episode = 1
        max_training_steps = steps
        total_reward = 0
        done = False

        history = {"steps": [], "score": [], "loss": [], "q": [], "epsilon": [], "mean_sigma": []}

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
                history["steps"].append(agent.environment_steps)
                history["score"].append(total_reward)
                history["loss"].append(np.mean(agent.loss_log) if agent.loss_log else np.nan)
                history["q"].append(np.mean(agent.q_log) if agent.q_log else np.nan)
                if agent.exploration_type == "epsilon":
                    history["epsilon"].append(agent.epsilon)

                elif agent.exploration_type == "mean_sigma":
                    history["mean_sigma"].append(agent.q_network.mean_sigma())  
                print(f"Episode {episode} Reward: {total_reward:.2f}")
                episode += 1
                total_reward = 0
                done = False

                agent.loss_log.clear()
                agent.q_log.clear()

            if step % (max_training_steps / 10) == 0: 
                print(f"Step: {step}")
                
        env.close()
        
        return history, agent, max_training_steps

    def evaluate_model(self, episodes, env):
        self.q_network.eval()
        self.epsilon = 0.0

        observation, info = env.reset()
        episode = 1
        step = 0
        total_reward = 0
        done = False
        rewards = []
        episode_lengths = []

        while episode < episodes + 1:
            
            state = self.preprocess_observation_grayscale(observation)
            action = self.choose_action(state)

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            observation = next_observation
            total_reward += reward
            step += 1

            if done:
                
                observation, info = env.reset()
                
                episode += 1
                rewards.append(total_reward)
                episode_lengths.append(step)
                step = 0
                total_reward = 0
                done = False

        env.close()
        
        return rewards, episode_lengths

def evaluate_model(agent, episodes, env):
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
    if hasattr(agent, "q_network"):
        agent.q_network.eval()
    if hasattr(agent, "online_net"):
        agent.online_net.eval()
    

    observation, info = env.reset()
    episode = 1
    step = 0
    total_reward = 0
    done = False
    rewards = []
    episode_lengths = []

    while episode < episodes + 1:
        
        state = agent.preprocess_observation_grayscale(observation)
        action = agent.choose_action(state)

        next_observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        observation = next_observation
        total_reward += reward
        step += 1

        if done:
            
            observation, info = env.reset()
            
            episode += 1
            rewards.append(total_reward)
            episode_lengths.append(step)
            step = 0
            total_reward = 0
            done = False

    env.close()
    
    return rewards, episode_lengths
                
        

# def group_episode_rewards(rewards, episode_training_steps, group_size):
#     grouped_rewards = []
#     grouped_steps = []

#     for i in range(0, len(rewards), group_size):
#         group = rewards[i:i + group_size]
#         grouped_rewards.append(sum(group) / len(group))
#         grouped_steps.append(episode_training_steps[i + group_size])

#     return grouped_steps, grouped_rewards

# #Allows plotting of average rewards across groups of episodes (won't work well for small number of episodes)
# def plot_grouped_rewards(rewards, group_size, episode, folder_name): #Folder name should be parent folder for algorithm ie "DQN", "Double_DQN"
#     grouped_steps, grouped_rewards = group_episode_rewards(rewards, group_size)

#     plt.plot(grouped_steps, grouped_rewards)
#     plt.xlabel("Episode")
#     plt.ylabel(f"Average Reward (Past {group_size} Episodes)")
#     plt.title("Training Progress")
#     os.makedirs(f"{folder_name}/Evidence/Plots", exist_ok=True)
#     plt.savefig(f"{folder_name}/Evidence/Plots/{folder_name}_{episode}_Episodes.png")
#     plt.close()
#     print("Plot Saved")

def save_model_weights(agent, steps, folder_name):
    PATH = f"{folder_name}/Model_Weights/{folder_name}_{steps}_Steps.pth"
    os.makedirs(f"{folder_name}/Model_Weights", exist_ok=True)
    torch.save(agent.q_network.state_dict(), PATH)
    print("Model Weights Saved")

def plot_training(history, folder, steps, window=20):
    path=f"{folder}/Evidence/Plots/training_progress_{steps}_steps.png"

    steps = np.array(history["steps"])
    score = np.array(history["score"])

    if len(score) == 0:
        return

    w = min(window, len(score))
    moving_avg = np.convolve(score, np.ones(w) / w, mode="valid")

    plt.figure(figsize=(11, 6))

    plt.plot(steps, score, alpha=0.3, label="Episode score")
    plt.plot(steps[w - 1:], moving_avg, linewidth=2,
             label=f"{w}-episode moving average")

    plt.title("Training Progress")
    plt.xlabel("Environment Steps")
    plt.ylabel("Episode Reward")
    plt.legend()
    plt.grid(alpha=0.3)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()

#4 Plots including max-Q over time from Sams main.py
# requires  history = {"steps": [], "score": [], "loss": [], "q": [], "epsilon": []} (no epsilon for noisy rainbow?)
def plot_training_detailed(history, folder, steps, exploration_type="epsilon", window=20,):
    path=f"{folder}/Evidence/Plots/training_progress_detailed_{steps}_steps.png"
    steps = np.array(history["steps"])
    score = np.array(history["score"])
    if len(score) == 0:
        return

    w = min(window, len(score))
    moving_avg = np.convolve(score, np.ones(w) / w, mode="valid")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    ax.plot(steps, score, alpha=0.3, label="Episode score")
    ax.plot(steps[w - 1:], moving_avg, linewidth=2, label=f"{w}-episode average")
    ax.set_title("Shaped episode reward")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Shaped reward")
    ax.legend()

    axes[0, 1].plot(steps, history["q"])
    axes[0, 1].set_title("Mean max-Q")
    axes[0, 1].set_xlabel("Environment steps")

    axes[1, 0].plot(steps, history["loss"])
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Mean loss per episode")
    axes[1, 0].set_xlabel("Environment steps")

    if exploration_type == "epsilon" and "epsilon" in history:
        axes[1, 1].plot(steps, history["epsilon"])
        axes[1, 1].set_title("Epsilon")
        axes[1, 1].set_xlabel("Environment steps")

    elif exploration_type == "mean_sigma" and "mean_sigma" in history:
        axes[1, 1].plot(steps, history["mean_sigma"])
        axes[1, 1].set_title("Mean Noise Sigma")
        axes[1, 1].set_xlabel("Environment steps")

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)



def save_training_history(history, model_name, steps):

    # Project root (parent of model folders)
    root = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(root, "training_histories.json")

    # Load existing runs
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            runs = json.load(f)
    else:
        runs = {}

    # Unique run identifier
    run_name = f"{model_name}_{steps}"

    # Add run
    runs[run_name] = {
        "model": model_name,
        "steps": steps,
        "history": history
    }

    # Save
    with open(filepath, "w") as f:
        json.dump(runs, f, indent=4)