import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import gymnasium as gym
import ale_py
import torch.nn as nn
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

from Default_DQN import environment_setup, plot_training, save_training_history
from customEnvironment import PacmanRewardWrapper

gym.register_envs(ale_py)


def make_env(return_videos=False, folder_name="PER"):
    env = environment_setup(return_videos=return_videos, folder_name=folder_name)
    return PacmanRewardWrapper(env, death_penalty=-20, time_penalty=-0.01, max_deaths=3)


def plot_rewards_by_steps(rewards, episode_end_steps, folder_name, moving_window=10):
    if not rewards:
        return

    rewards_array = np.asarray(rewards, dtype=np.float64)
    moving_average = np.array([
        rewards_array[max(0, i - moving_window + 1):i + 1].mean()
        for i in range(len(rewards_array))
    ])

    os.makedirs(os.path.join(folder_name, "Evidence", "Plots"), exist_ok=True)
    plt.plot(episode_end_steps, rewards_array, alpha=0.3, label="Episode Reward")
    plt.plot(episode_end_steps, moving_average, linewidth=2, label=f"{moving_window}-Episode Moving Average")
    plt.xlabel("Environment Steps")
    plt.ylabel("Episode Reward")
    plt.title("PER Training Progress by Environment Steps")
    plt.legend()
    plot_path = os.path.join(folder_name, "Evidence", "Plots", "PER_Training_Steps.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Step-based plot saved to {plot_path}")


# Q-network Architecture
class DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        # super is needed here to register the submodules (self.conv and self.fc), because they use items in nn.ModuleList
        super().__init__()
        # adds the layers for a CNN
        self.conv = nn.Sequential(
            #params:(inputchannels, outputchannels, ks, stride)
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

    def forward(self, x):
        x = self.conv(x.float() / 255.0)
        x = self.fc(x)
        return x

# 1d array for tree, index 0 = root, left child = 2* i +1 , right child = 2*i+2, i = node index
# parent in 1d array = (i-1) // 2
# Prioritized Experience Replay comes in two parts, sum tree and the PER

# Sum Tree implementation
class SumTree():
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity -1) # the tree is a 1d numpy array
        self.write_ptr = 0
        self.data = [None] * capacity # the buffer that will store our transitions
        self.num_of_entries = 0 # shows how many samples the buffer holds

    def add (self, priority, data): 
        # transition_tuple = np.zeros(self.capacity, dtype=object)
        tree_idx = self.write_ptr + self.capacity -1
        self.update(tree_idx, priority) # From the function below
        # transition_tuple[self.write_ptr] = data
        self.data[self.write_ptr] = data
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.num_of_entries = min(self.num_of_entries + 1, self.capacity)

    def update(self, tree_idx, priority):
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change
            

    # gets leaf node 
    def get(self, value): 
        # repeat until reach a leaf node
       parent = 0
       
       while parent < self.capacity - 1: # while not a leaf node
            left_child = 2 * parent + 1
            right_child = left_child + 1
            if value <= self.tree[left_child]:
                parent = left_child
            else:
                value -= self.tree[left_child]
                parent = right_child

       data_idx = parent - (self.capacity -1) # opposite of the add function, to get index of the data in the buffer 
       return parent, self.tree[parent], self.data[data_idx] # parent here is the leaf node index

# PER implementation
class PrioritizedReplayBuffer():
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment_per_sample=0.001, epsilon=1e-6):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment_per_sample = beta_increment_per_sample
        self.epsilon = epsilon
        self.max_priority = 1.0 

    # Allows the PER buffer to store n-step transitions
    def __len__(self):
        return self.tree.num_of_entries

    # Changed the parameters to *transition just to pack it all into a tuple
    def add(self, *transition):
        self.transition = transition
        priority = self.max_priority # New entries are added with max priority so that they arent left out of the sampling
        self.tree.add(priority, self.transition)

    def sample(self, batch_size):
        # stratified sampling
        total = self.tree.tree[0]
        segment = total / batch_size 
        leaf_array = []
        priority_array = []
        data_array = []
        
        for i in range(batch_size):
            value = random.uniform(i * segment, (i+1) * segment)
            leaf_idx, priority, data = self.tree.get(value)
            leaf_array.append(leaf_idx)
            priority_array.append(priority)
            data_array.append(data)
        
        priorities = np.array(priority_array)
        probability = priorities / total
        weights = (1 / (self.tree.num_of_entries * probability)) ** self.beta 

        normalized_weights = weights / np.max(weights)

        self.beta = min(1.0, self.beta + self.beta_increment_per_sample)

        return(data_array, leaf_array, normalized_weights)

    def update_priorities(self, indices, td_errors):
        for (idx, error) in zip(indices, td_errors):
            p = (abs(error) + self.epsilon) ** self.alpha

            self.tree.update(idx, p)
            self.max_priority = max(self.max_priority, p)

class PERAgent():
    def __init__(self, online_net, target_net, buffer_capacity, num_actions=None):
        self.online_net = online_net
        self.target_net = target_net
        self.num_actions = num_actions if num_actions is not None else online_net.fc[-1].out_features
        target_net.load_state_dict(online_net.state_dict())
        target_net.eval()

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.online_net.to(self.device)
        self.target_net.to(self.device)

        self.optimizer = torch.optim.Adam(online_net.parameters(), lr=1e-4)
        self.loss_function = torch.nn.HuberLoss(delta=1.0, reduction = 'none')
        self.buffer = PrioritizedReplayBuffer(capacity = buffer_capacity) 
        self.epsilon_start = 1.0
        self.epsilon_end = 0.05
        self.epsilon_decay_steps = 2000000
        self.step_count = 0

    def current_epsilon(self):
        return max(self.epsilon_end, self.epsilon_start - (self.step_count / self.epsilon_decay_steps))

    def select_action(self, state, eval_mode=False):
        if not eval_mode and random.random() < self.current_epsilon():
            return random.randrange(self.num_actions)

        state_tensor = torch.as_tensor(np.array(state), device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)
            return q_values.argmax().item()

    
    def save(self, path, episode=0,):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": int(self.step_count),
            "episode": int(episode),
            "num_actions": int(self.num_actions),
            "beta": float(self.buffer.beta),
            "max_priority": float(self.buffer.max_priority),
        }
        torch.save(checkpoint, path)
        print(f"Saved PER checkpoint to {path}")

    def load(self, path, resume_training=False):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and "online_net" in checkpoint:
            self.online_net.load_state_dict(checkpoint["online_net"])
            if "target_net" in checkpoint:
                self.target_net.load_state_dict(checkpoint["target_net"])
            else:
                self.target_net.load_state_dict(self.online_net.state_dict())
            if resume_training:
                if "optimizer" in checkpoint:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                self.step_count = checkpoint.get("step_count", 0)
                self.buffer.beta = checkpoint.get("beta", self.buffer.beta)
                self.buffer.max_priority = checkpoint.get("max_priority", self.buffer.max_priority)
            loaded_episode = checkpoint.get("episode", 0)
        else:
            # Also supports raw state_dict files saved via torch.save(net.state_dict(), path)
            self.online_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(self.online_net.state_dict())
            loaded_episode = 0

        if resume_training:
            self.online_net.train()
        else:
            self.online_net.eval()
        self.target_net.eval()
        return loaded_episode

    def train_step(self, batch_size):
        # Check if buffer has enough samples:
        if self.buffer.tree.num_of_entries < batch_size:
            return # not enough data yet

        data_array, leaf_indices, weights = self.buffer.sample(batch_size)

        # Extract all the data out from the transition tuple
        states, actions, rewards, next_states, dones = zip(*data_array)
        
        # Conversion to tensor, datatypes and to chose the device to run the training step on
        # Conversion to batched python tensors

        """
        Expected shapes
        states:      [batch_size, 4, 84, 84]
        actions:     [batch_size, 1]
        rewards:     [batch_size, 1]
        next_states: [batch_size, 4, 84, 84]
        dones:       [batch_size, 1]
        weights:     [batch_size, 1]
        unsqueeze to add the dimentionality at the end (turns into column tensor), shape compatible operations
        """

        states = torch.tensor(np.array(states), dtype = torch.float32, device = self.device)
        actions = torch.tensor(np.array(actions), dtype = torch.long, device = self.device).unsqueeze(1)
        rewards = torch.tensor(np.array(rewards), dtype = torch.float32, device = self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype = torch.float32, device = self.device)
        dones = torch.tensor(np.array(dones), dtype= torch.float32, device = self.device).unsqueeze(1)
        weights = torch.tensor(weights, dtype = torch.float32, device = self.device).unsqueeze(1)

        current_q = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * 0.99 * max_next_q

        loss_elements = self.loss_function(current_q, target_q)
        loss = (weights * loss_elements).mean()

        # backprop                   
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Compute TD errors 
        td_error = (target_q - current_q).abs().detach().cpu().numpy().flatten()
        self.buffer.update_priorities(leaf_indices, td_error)

def load_per_agent(path, num_actions=None, buffer_capacity=100000, resume_training=False):
    """Instantiate a PERAgent and load saved parameters from `path`."""
    if num_actions is None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and "num_actions" in checkpoint:
            num_actions = checkpoint["num_actions"]
        else:
            env = make_env(return_videos=False)
            num_actions = env.action_space.n
            env.close()

    online_net = DQN(input_shape=(4, 84, 84), num_actions=num_actions)
    target_net = DQN(input_shape=(4, 84, 84), num_actions=num_actions)
    agent = PERAgent(online_net, target_net, buffer_capacity=buffer_capacity, num_actions=num_actions)
    agent.load(path, resume_training=resume_training)
    return agent


def train_per(
    #Comment out max episodes if we want to run for a certain number of steps instead of episodes
    # max_episodes=500,

    # Comment out max_training_steps if we want to run for a certain number of episodes
    max_training_steps=500000,
    warmup_steps=5000,
    batch_size=32,
    train_freq=4,
    target_update_freq=2000,
    buffer_capacity=100000,
    save_freq=50,
    folder_name="PER",
    return_videos=False,
    resume_from=None,
):
    """Train a PERAgent on MsPacman and save checkpoints + grouped reward plots."""
    env = make_env(return_videos=return_videos, folder_name=folder_name)
    num_actions = env.action_space.n

    online_net = DQN(input_shape=(4, 84, 84), num_actions=num_actions)
    target_net = DQN(input_shape=(4, 84, 84), num_actions=num_actions)
    agent = PERAgent(online_net, target_net, buffer_capacity=buffer_capacity, num_actions=num_actions)

    start_episode = 1
    if resume_from is not None:
        loaded_episode = agent.load(resume_from, resume_training=True)
        start_episode = loaded_episode + 1

    # Replay Buffer Warmup Loop
    state, _ = env.reset()
    for _ in range(warmup_steps):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        agent.buffer.add(state, action, reward, next_state, done)
        state = next_state
        if done:
            state, _ = env.reset()

    total_steps = agent.step_count
    raw_rewards = []
    shaped_rewards = []
    best_raw_reward = float("-inf")
    weights_dir = os.path.join(folder_name, "Model_Weights")
    model_name = os.path.basename(os.path.normpath(folder_name))

    """
    Training Loop for using Steps
    For Episode learning, we iterate through episodes and watch for when they end, and within these episodes,
    we look out for the number of steps taken and when to update the target network and save the model weights

    In the case for Steps now, we iterate through steps, noting down when episodes end, 
    to update target network, save model weights, and to also reset the environment after each episode.
    """

    total_steps = agent.step_count
    target_steps = total_steps + max_training_steps
    episode = start_episode
    completed_episodes = 0
    raw_rewards = []
    shaped_rewards = []
    episode_end_steps = []
    best_raw_reward = float("-inf")

    while total_steps < target_steps:
        state, _ = env.reset() # Resets the environment at the start of each episode
        episode_raw_reward = 0.0
        episode_shaped_reward = 0.0
        done = False # Used to track whether episodes are finished

        while not done and total_steps < target_steps:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action) # Found in the customEnvironment.py file
            done = terminated or truncated


            agent.buffer.add(state, action, reward, next_state, done)
            episode_raw_reward += info.get("raw_reward", reward)
            episode_shaped_reward += reward
            total_steps += 1
            agent.step_count += 1

            # This is for batched training, we only want to train the network every train_freq(4) steps
            if total_steps % train_freq == 0: 
                agent.train_step(batch_size)

            # train the target network every target_update_freq steps
            if total_steps % target_update_freq == 0:
                agent.target_net.load_state_dict(agent.online_net.state_dict())

            state = next_state


        raw_rewards.append(episode_raw_reward)
        shaped_rewards.append(episode_shaped_reward)
        episode_end_steps.append(total_steps)

        if done:
            completed_episodes += 1

        print(
        f"Episode {episode:4d} | "
        f"Steps {total_steps:7d}/{target_steps} | "
        f"Raw {episode_raw_reward:7.1f} | "
        f"Shaped {episode_shaped_reward:7.1f} | "
        f"Epsilon {agent.current_epsilon():.3f} | "
        f"Buffer {agent.buffer.tree.num_of_entries:6d}"
    )   
        

        if episode_raw_reward > best_raw_reward:
            best_raw_reward = episode_raw_reward
            agent.save(os.path.join(weights_dir, f"{model_name}_best.pth"), episode=episode)

        if save_freq and episode % save_freq == 0:
            agent.save(os.path.join(weights_dir, f"{model_name}_{episode}_Episodes.pth"), episode=episode)

        if done:
            episode += 1

    agent.save(os.path.join(weights_dir, f"{model_name}_last.pth"), episode=episode)

    history = {
        "steps": episode_end_steps,
        "score": shaped_rewards,
    }

    plot_training(history, folder_name, total_steps, window=10)
    save_training_history(history, folder_name, total_steps)

    print(
        f"Training finished at step {total_steps}: "
        f"{completed_episodes} completed episodes, "
        f"{len(raw_rewards)} episode segments"
    )
    env.close()

    return agent, raw_rewards, shaped_rewards


    """
    Episode wise training loop, where we iterate through episodes, watch out for when they end

    Comment out for step-based learning
    """


    """
    for episode in range(start_episode, start_episode + max_episodes):
        state, _ = env.reset()
        episode_raw_reward = 0.0
        episode_shaped_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.buffer.add(state, action, reward, next_state, done)
            state = next_state

            episode_raw_reward += info.get("raw_reward", reward)
            episode_shaped_reward += reward
            total_steps += 1
            agent.step_count += 1

            if total_steps % train_freq == 0:
                agent.train_step(batch_size)

            if total_steps % target_update_freq == 0:
                agent.target_net.load_state_dict(agent.online_net.state_dict())

        raw_rewards.append(episode_raw_reward)
        shaped_rewards.append(episode_shaped_reward)
        print(
            f"Episode {episode:4d}/{start_episode + max_episodes - 1} | "
            f"Steps: {total_steps:7d} | Raw Score: {episode_raw_reward:6.1f} | "
            f"Shaped: {episode_shaped_reward:6.1f} | Epsilon: {agent.current_epsilon():.3f} | "
            f"Buffer: {agent.buffer.tree.num_of_entries}"
        )

        if episode_raw_reward > best_raw_reward:
            best_raw_reward = episode_raw_reward
            agent.save(os.path.join(weights_dir, f"{model_name}_best.pth"), episode=episode)

        if save_freq and episode % save_freq == 0:
            agent.save(os.path.join(weights_dir, f"{model_name}_{episode}_Episodes.pth"), episode=episode)

    final_episode = start_episode + max_episodes - 1
    if not save_freq or final_episode % save_freq != 0:
        agent.save(os.path.join(weights_dir, f"{model_name}_{final_episode}_Episodes.pth"), episode=final_episode)
    env.close()

    if shaped_rewards:
        group_size = max(1, min(10, len(shaped_rewards)))
        plot_grouped_rewards(shaped_rewards, group_size, final_episode, folder_name)

    return agent, raw_rewards, shaped_rewards
    """


def evaluate_per(weights_path, episodes=5, return_videos=False, folder_name="PER"):
    """Load a trained PERAgent and evaluate it greedily without exploration."""
    env = make_env(return_videos=return_videos, folder_name=folder_name)
    agent = load_per_agent(weights_path, num_actions=env.action_space.n, resume_training=False)

    scores = []
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        episode_score = 0.0

        while not done:
            action = agent.select_action(state, eval_mode=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = next_state
            episode_score += info.get("raw_reward", reward)

        scores.append(episode_score)
        print(f"Eval Episode {episode}/{episodes} | Raw Score: {episode_score:6.1f}")

    env.close()
    return scores

# Python calls this automatically
if __name__ == "__main__":
    train_per()
    # This is for im testing this locally, it will print using the parameters defined in train_per()
    

""" TESTS """

# Tree test 
"""
tree = SumTree(capacity = 4)
tree.add(1, "state_A")
tree.add(2, "state_B")
tree.add(3, "state_C")
tree.add(4, "state_D")
print("Total Priority: ", tree.tree[0])
idx, priority, data = tree.get(3)
print("Sampled: ", data)
"""

# small test to check the shape of the output of the network
"""
network = DQN(input_shape=(4, 84, 84),
              num_actions=env.action_space.n
              )
dummy_input = torch.zeros(1,4,84,84) # zeros creates tensor
output = network(dummy_input)
print("Output shape: ", output.shape)
"""