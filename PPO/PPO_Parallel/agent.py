import numpy as np
import torch
from types import SimpleNamespace
from PPO.model import PPO
from PPO.rollout_buffer import rolloutBuffer


class Agent:
    def __init__(self, env):
        self.rolloutBuffer = rolloutBuffer(50000)
        model_env = SimpleNamespace(action_space=env.single_action_space)
        self.q_network = PPO(model_env)
        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)
        self.batch_size = 32
        self.n_epochs = 4
        self.environment_steps = 0
        self.action_size = env.single_action_space.n

        self.loss_log = []
        self.value_log = []
        self.policy_log = []
        self.entropy_log = []

        self.gae_lambda = 0.95
        self.gamma = 0.99
        self.clip_epsilon = 0.2
        self.entropy_coefficient = 0.02
        self.value_coefficient = 0.5

    def choose_action(self, states):
        self.environment_steps += states.shape[0]
        with torch.no_grad():
            action_logits, state_values = self.q_network(states)
            action_distribution = torch.distributions.Categorical(logits=action_logits)
            actions = action_distribution.sample()
            log_probs = action_distribution.log_prob(actions)

        return actions.cpu().numpy(), log_probs.detach(), state_values.squeeze(-1).detach()

    def compute_gae(self, rewards, values, next_values, terminated, truncated):
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(rewards.shape[1], dtype=rewards.dtype)

        for t in reversed(range(rewards.shape[0])):
            nonterminal = (~terminated[t]).float()
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            episode_continues = (~(terminated[t] | truncated[t])).float()
            gae = delta + self.gamma * self.gae_lambda * episode_continues * gae
            advantages[t] = gae

        return advantages + values, advantages

    def get_values(self, states):
        with torch.no_grad():
            _, state_values = self.q_network(states)
        return state_values.squeeze(-1)

    def learn(self):
        batch = self.rolloutBuffer.get_all()
        if not batch:
            return

        values, actions, rewards, terminated, truncated, old_log_probs, states, next_values = zipExperience(batch)
        returns, advantages = self.compute_gae(
            rewards, values, next_values, terminated, truncated
        )

        states = states.flatten(0, 1)
        actions = actions.flatten()
        old_log_probs = old_log_probs.flatten()
        returns = returns.flatten()
        advantages = advantages.flatten()

        if len(states) < self.batch_size:
            return

        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )

        entropy_values = []
        policy_losses = []
        value_losses = []

        for _ in range(self.n_epochs):
            indices = torch.randperm(len(states))

            for start in range(0, len(states), self.batch_size):
                batch_indices = indices[start:start + self.batch_size]
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                action_logits, state_values = self.q_network(batch_states)
                new_distribution = torch.distributions.Categorical(logits=action_logits)
                new_log_probs = new_distribution.log_prob(batch_actions)
                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                clipped_ratios = torch.clamp(
                    ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon
                )

                policy_loss = -torch.min(
                    ratios * batch_advantages,
                    clipped_ratios * batch_advantages,
                ).mean()
                value_loss = torch.nn.functional.mse_loss(
                    state_values.squeeze(-1), batch_returns
                )
                entropy_loss = new_distribution.entropy().mean()
                total_loss = (
                    policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy_loss
                )

                self.optimiser.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5)
                self.optimiser.step()

                entropy_values.append(entropy_loss.item())
                self.loss_log.append(total_loss.item())
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())

        self.entropy_log.append(float(np.mean(entropy_values)))
        self.policy_log.append(float(np.mean(policy_losses)))
        self.value_log.append(float(np.mean(value_losses)))
        self.rolloutBuffer.clear()

    def remember(
        self, states, actions, rewards, terminated, truncated,
        log_probs, state_values, next_state_values
    ):
        experience = [
            states.detach().cpu(),
            torch.as_tensor(actions, dtype=torch.long),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(terminated, dtype=torch.bool),
            torch.as_tensor(truncated, dtype=torch.bool),
            log_probs.detach().cpu(),
            state_values.detach().cpu(),
            next_state_values.detach().cpu(),
        ]
        self.rolloutBuffer.add(experience)


def zipExperience(batch):
    states, actions, rewards, terminated, truncated, old_log_probs, values, next_values = zip(*batch)
    return (
        torch.stack(values),
        torch.stack(actions),
        torch.stack(rewards),
        torch.stack(terminated),
        torch.stack(truncated),
        torch.stack(old_log_probs),
        torch.stack(states),
        torch.stack(next_values),
    )
