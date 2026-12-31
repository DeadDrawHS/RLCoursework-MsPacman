import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from Default_DQN import environment_setup, plot_training, plot_training_detailed, save_training_history
from customEnvironment import PacmanRewardWrapper

gym.register_envs(ale_py)

"""
Standard DQN gives out discrete answers, which leaves out a lot of additional information

Formally, it ignores risk and variance within the environment
Distributional RL gives us a probability distribution of possible scores if I take an action

Mechanism:
To compute this for nns, we create a fixed histogram of 51 discrete values between a min and max return value
(Usually -10 - 10), so we will have 51 intervals between -10 and 10. These are called support atoms

1. To pick an action, calculate expected value by taking the weighted sum of the state-action Q-table, then take
    argmax
2. Bellman shift. Take step and get reward, shift return atom 
3. the shift will cause our atom to land between the fixed interval values, so probability is split, take the neighbour
    with the higher probability
4. Use Cross-Entropy loss to train the network 

This improves DQN through allowing the agents conv nn to learn much richer representations of the game state 
(more info)

"""

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def make_env(return_videos=False, folder_name="DIST_RL"):
    env = environment_setup(return_videos=return_videos, folder_name=folder_name)
    return PacmanRewardWrapper(env, death_penalty=-20, time_penalty=-0.01, max_deaths=3)


class C51Network(nn.Module):
    def __init__(self, num_actions, num_atoms=51, v_min=-100.0, v_max=500.0):
        super().__init__()
        self.v_min = v_min
        self.v_max = v_max
        self.num_actions = num_actions
        self.num_atoms = num_atoms

        # Creating the range of bins for the atoms, linspace creates a 1d tensor, which will hold our values
        self.register_buffer("supports", torch.linspace(self.v_min, self.v_max, self.num_atoms))

        self.conv = nn.Sequential(
            # we want dimensions 3136 = 64 x 7 x 7 
            nn.Conv2d(4, 32, kernel_size = 8, stride = 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size = 4, stride = 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size = 3, stride = 1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.linear = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions * num_atoms)

        )

    def get_q_values(self, x):
        probs =self.forward(x)
        # shape: ( batch, num_actions, 51)
        # Mulitply the probabilities by the actual atom value and sum the last dimension(dim=-1)  
        q_values = (probs * self.supports).sum(dim=-1)
        return q_values


    def forward(self, x):
        x = x.float() / 255.0
        x = self.conv(x)
        output = self.linear(x)

        output = output.view(-1, self.num_actions, self.num_atoms) # reshape
        output = F.softmax(output, dim=-1) # get a probability distribution 
        return output

    # Bellman Update for categorical projection
    """

    """

    # Categorical Projection (Vectorized PyTorch implementation for massive speedup)
    @staticmethod
    def project_q_value_distributions(next_dist, rewards, dones, gamma, num_atoms, v_min, v_max, supports):
        batch_size = rewards.size(0)
        spacing_between_bins = (v_max - v_min) / (num_atoms - 1)

        # 1. Vectorized Bellman Shift:
        # Instead of looping over 51 atoms one by one, compute the shift for all (batch_size, num_atoms) simultaneously.
        # supports.unsqueeze(0) expands shape to (1, num_atoms). PyTorch broadcasts (batch_size, 1) + (1, num_atoms).
        Tz = torch.clamp(rewards + (1 - dones) * gamma * supports.unsqueeze(0), v_min, v_max)

        # 2. Continuous atom indices across the entire batch: shape (batch_size, num_atoms)
        b = (Tz - v_min) / spacing_between_bins
        lower_bound = b.floor().long()
        upper_bound = b.ceil().long()

        # Handle edge case where b lands exactly on an integer (lower_bound == upper_bound).
        # Nudge bounds so the probability mass weights (upper - b) and (b - lower) don't both collapse to 0.
        lower_bound[(upper_bound > 0) & (lower_bound == upper_bound)] -= 1
        upper_bound[(lower_bound < (num_atoms - 1)) * (lower_bound == upper_bound)] += 1

        # 3. Compute probability mass fractions for all atoms and batch items simultaneously
        mass_lower = next_dist * (upper_bound.float() - b)
        mass_upper = next_dist * (b - lower_bound.float())

        # 4. Vectorized accumulation using 1D index_add_ (replaces the nested 'for j' and 'for i' Python loops):
        # We calculate an offset per batch item so we can flatten proj_dist into 1D and write directly in C++.
        proj_dist = torch.zeros((batch_size, num_atoms), device=rewards.device)
        offset = (
            torch.linspace(0, (batch_size - 1) * num_atoms, batch_size, device=rewards.device)
            .long()
            .unsqueeze(1)
            .expand(batch_size, num_atoms)
        )

        # Flattened accumulation in C++:
        proj_dist.view(-1).index_add_(0, (lower_bound + offset).view(-1), mass_lower.view(-1))
        proj_dist.view(-1).index_add_(0, (upper_bound + offset).view(-1), mass_upper.view(-1))

        return proj_dist


class ReplayBuffer:

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, experience):
        self.memory.append(experience)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


GAMMA = 0.99
BATCH_SIZE = 32

# this is my own plotting function, I will use the plotting function in Default_DQN for consistency 
# def plot_rewards_by_steps(rewards, episode_end_steps, folder_name, moving_window=10):
#     if not rewards:
#         return

#     rewards_array = np.asarray(rewards, dtype=np.float64)
#     moving_average = np.array([
#         rewards_array[max(0, i - moving_window + 1):i + 1].mean()
#         for i in range(len(rewards_array))
#     ])

#     os.makedirs(os.path.join(folder_name, "Evidence", "Plots"), exist_ok=True)
#     plt.plot(episode_end_steps, rewards_array, alpha=0.3, label="Episode Reward")
#     plt.plot(episode_end_steps, moving_average, linewidth=2, label=f"{moving_window}-Episode Moving Average")
#     plt.xlabel("Environment Steps")
#     plt.ylabel("Episode Reward")
#     plt.title("C51 Training Progress by Environment Steps")
#     plt.legend()
#     plot_path = os.path.join(folder_name, "Evidence", "Plots", "DIST_RL_Training_Steps.png")
#     plt.savefig(plot_path)
#     plt.close()
#     print(f"Step-based plot saved to {plot_path}")


class C51Agent():
    def __init__(self, num_actions, num_atoms=51, v_min=-100.0, v_max=500.0):
        self.device = device
        self.online_net = C51Network(num_actions, num_atoms=num_atoms, v_min=v_min, v_max=v_max).to(device)
        self.target_net = C51Network(num_actions, num_atoms=num_atoms, v_min=v_min, v_max=v_max).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=1e-4)
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.99999 # same schedule as Default_DQN
        self.num_actions = num_actions
        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE

    def select_action(self, state, eval_mode=False):
        if not eval_mode and random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        with torch.no_grad(): # during gameplay we dont want gradients
            state_tensor = torch.from_numpy(np.array(state)).unsqueeze(0).to(self.device)
            q_values = self.online_net.get_q_values(state_tensor)
            return q_values.argmax(dim=1).item()

    def save(self, path, episode=0, total_steps=0):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": float(self.epsilon),
            "episode": int(episode),
            "total_steps": int(total_steps),
            "num_actions": int(self.num_actions),
            "num_atoms": int(self.online_net.num_atoms),
            "v_min": float(self.online_net.v_min),
            "v_max": float(self.online_net.v_max),
        }
        torch.save(checkpoint, path)
        print(f"Saved C51 checkpoint to {path}")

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
                self.epsilon = checkpoint.get("epsilon", self.epsilon)
            loaded_episode = checkpoint.get("episode", 0)
            loaded_steps = checkpoint.get("total_steps", 0)
        else:
            # Also supports raw state_dict files saved via torch.save(net.state_dict(), path)
            self.online_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(self.online_net.state_dict())
            loaded_episode = 0
            loaded_steps = 0

        if resume_training:
            self.online_net.train()
        else:
            self.online_net.eval()
        self.target_net.eval()
        return loaded_episode, loaded_steps


    def learn(self, replay_buffer):
        if len(replay_buffer) < self.batch_size:
            return

        experiences = replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*experiences)

        states = torch.tensor(np.array(states), dtype = torch.float32, device = self.device)
        actions = torch.tensor(np.array(actions), dtype = torch.long, device = self.device).unsqueeze(1) # .gather needs int64 or long
        rewards = torch.tensor(np.array(rewards), dtype = torch.float32, device = self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype = torch.float32, device = self.device)
        dones = torch.tensor(np.array(dones), dtype = torch.float32, device = self.device).unsqueeze(1)


        with torch.no_grad():
            next_q = self.target_net.get_q_values(next_states)
            next_actions = next_q.argmax(dim=1, keepdim=True)

            next_dist_all = self.target_net(next_states)

            next_actions_expanded = next_actions.unsqueeze(-1).expand(-1, -1, self.online_net.num_atoms)
            next_dist = next_dist_all.gather(1,next_actions_expanded).squeeze(1) 

            target_dist = self.online_net.project_q_value_distributions(next_dist, rewards, dones, self.gamma, self.online_net.num_atoms, self.online_net.v_min, self.online_net.v_max, self.online_net.supports)

        current_dist_all = self.online_net(states)

        actions_expanded = actions.unsqueeze(-1).expand(-1, -1, self.online_net.num_atoms)
        pred_dist = current_dist_all.gather(1, actions_expanded).squeeze(1)

        loss = - (target_dist * torch.log(pred_dist + 1e-8)).sum(dim=-1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Same metrics as Default_DQN: batch loss and mean max-Q of the sampled states
        with torch.no_grad():
            q_values = (current_dist_all * self.online_net.supports).sum(dim=-1)
        return loss.item(), q_values.max(dim=1)[0].mean().item()



def load_c51_agent(path, num_actions=None, num_atoms=51, v_min=-100.0, v_max=500.0, resume_training=False):
    """Instantiate a C51Agent and load saved parameters from `path`."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "online_net" in checkpoint:
        num_actions = checkpoint.get("num_actions", num_actions)
        num_atoms = checkpoint.get("num_atoms", num_atoms)
        v_min = checkpoint.get("v_min", v_min)
        v_max = checkpoint.get("v_max", v_max)

    if num_actions is None:
        env = make_env(return_videos=False)
        num_actions = env.action_space.n
        env.close()

    agent = C51Agent(num_actions, num_atoms=num_atoms, v_min=v_min, v_max=v_max)
    agent.load(path, resume_training=resume_training)
    return agent


def train_c51(
    max_training_steps=500000,
    warmup_steps=5000,
    target_update_freq=2000,
    train_freq=4,
    buffer_capacity=100000,
    save_freq=10000,
    folder_name="DIST_RL",
    return_videos=False,
    resume_from=None,
    num_atoms=51,
    v_min=-100.0,
    v_max=500.0,
):
    """Train C51 for an environment-step budget and save checkpoints periodically."""
    env = make_env(return_videos=return_videos, folder_name=folder_name)
    num_actions = env.action_space.n
    agent = C51Agent(num_actions, num_atoms=num_atoms, v_min=v_min, v_max=v_max)
    replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    start_episode = 1
    total_steps = 0
    if resume_from is not None:
        loaded_episode, total_steps = agent.load(resume_from, resume_training=True)
        start_episode = loaded_episode + 1

    target_steps = total_steps + max_training_steps
    episode = start_episode
    completed_episodes = 0
    raw_rewards = []
    shaped_rewards = []
    episode_end_steps = []
    episode_losses = []
    episode_qs = []
    episode_epsilons = []
    loss_log = []
    q_log = []
    best_raw_reward = float("-inf")
    weights_dir = os.path.join(folder_name, "Model_Weights")
    model_name = os.path.basename(os.path.normpath(folder_name))

    while total_steps < target_steps:
        state, _ = env.reset()
        done = False
        episode_raw_reward = 0.0
        episode_shaped_reward = 0.0

        while not done and total_steps < target_steps:
            total_steps += 1
            if total_steps < warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)

            next_state, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated

            episode_raw_reward += step_info.get("raw_reward", reward)
            episode_shaped_reward += reward

            replay_buffer.add((state, action, reward, next_state, done))
            state = next_state

            if total_steps >= warmup_steps and total_steps % train_freq == 0:
                metrics = agent.learn(replay_buffer)
                if metrics is not None:
                    loss_log.append(metrics[0])
                    q_log.append(metrics[1])

            if total_steps >= warmup_steps and total_steps % target_update_freq == 0:
                agent.target_net.load_state_dict(agent.online_net.state_dict())

            agent.epsilon = max(agent.epsilon_min, agent.epsilon_decay ** total_steps)

        raw_rewards.append(episode_raw_reward)
        shaped_rewards.append(episode_shaped_reward)
        episode_end_steps.append(total_steps)
        episode_losses.append(float(np.mean(loss_log)) if loss_log else np.nan)
        episode_qs.append(float(np.mean(q_log)) if q_log else np.nan)
        episode_epsilons.append(agent.epsilon)
        loss_log.clear()
        q_log.clear()

        if done:
            completed_episodes += 1

        print(
            f"Episode {episode:4d} | "
            f"Steps {total_steps:7d}/{target_steps} | "
            f"Raw {episode_raw_reward:7.1f} | "
            f"Shaped {episode_shaped_reward:7.1f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

        if episode_raw_reward > best_raw_reward:
            best_raw_reward = episode_raw_reward
            agent.save(
                os.path.join(weights_dir, f"{model_name}_best.pth"),
                episode=episode,
                total_steps=total_steps,
            )

        if save_freq and total_steps % save_freq == 0:
            agent.save(
                os.path.join(weights_dir, f"{model_name}_{total_steps}_Steps.pth"),
                episode=episode,
                total_steps=total_steps,
            )

        if done:
            episode += 1

    agent.save(
        os.path.join(weights_dir, f"{model_name}_last.pth"),
        episode=episode,
        total_steps=total_steps,
    )

    history = {
        "steps": episode_end_steps, 
        "score": shaped_rewards,
        "loss": episode_losses,
        "q": episode_qs,
        "epsilon": episode_epsilons,
        }

    save_training_history(history, model_name, total_steps)
    plot_training(history, folder_name, total_steps, window = 10)
    plot_training_detailed(history, folder_name, total_steps, window=20)

    print(
        f"Training finished at step {total_steps}: "
        f"{completed_episodes} completed episodes, "
        f"{len(raw_rewards)} episode segments"
    )
    env.close()

    return agent, raw_rewards, shaped_rewards


# def evaluate_c51(weights_path, episodes=5, return_videos=False, folder_name="DIST_RL"):
#     """Load a trained C51Agent and evaluate it greedily without exploration."""
#     env = make_env(return_videos=return_videos, folder_name=folder_name)
#     agent = load_c51_agent(weights_path, num_actions=env.action_space.n, resume_training=False)

#     scores = []
#     for episode in range(1, episodes + 1):
#         state, _ = env.reset()
#         done = False
#         episode_score = 0.0

#         while not done:
#             action = agent.select_action(state, eval_mode=True)
#             next_state, reward, terminated, truncated, step_info = env.step(action)
#             done = terminated or truncated
#             state = next_state
#             episode_score += step_info.get("raw_reward", reward)

#         scores.append(episode_score)
#         print(f"Eval Episode {episode}/{episodes} | Raw Score: {episode_score:6.1f}")

#     env.close()
#     return scores




if __name__ == "__main__":
    train_c51(max_training_steps=500000)







        




                