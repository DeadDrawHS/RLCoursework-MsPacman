

import torch
from model import PPO
from rollout_buffer import rolloutBuffer
import numpy as np

class PPO_Agent:

    def __init__(self, env):
      self.rolloutBuffer = rolloutBuffer(50000)
      self.q_network = PPO(env)
      
      self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=0.0001)
      self.batch_size = 32
      self.n_epochs = 4
      self.environment_steps = 0
                  

      self.learn_steps = 0
      self.action_size = env.action_space.n
      
      self.loss_log = []
      self.value_log = []
      self.policy_log = []
      self.entropy_log = []
      
      self.gae_lambda = 0.95
      self.gamma = 0.99
      
      self.clip_epsilon = 0.2
      self.entropy_coefficient = 0.02
      self.value_coefficient = 0.5

    def choose_action(self, state):
        self.environment_steps += 1
        with torch.no_grad():
            action_logits, state_values = self.q_network(state)

            action_distribution = torch.distributions.Categorical(
                logits=action_logits
            )

            action = action_distribution.sample()
            log_prob = action_distribution.log_prob(action)

        return (
            action.item(),
            log_prob.squeeze(),
            state_values.squeeze()
        )
    
    def compute_gae(self, rewards, values, next_values, terminated, truncated):
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_values[t] * (1 - terminated[t]) - values[t]
            done = terminated[t] or truncated[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - done) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values)]
        return returns, advantages
    
    def get_value(self, state):
        with torch.no_grad():
            _, state_value = self.q_network(state)
        return state_value.squeeze().item()

    def learn(self):

        batch = self.rolloutBuffer.get_all()
        if len(batch) < self.batch_size:
            return
        
        values, actions, rewards, terminated, truncated, old_log_probs, states, next_values = zipExperience(batch)
        
        returns, advantages = self.compute_gae(rewards, values, next_values, terminated, truncated)
        returns = torch.tensor(returns, dtype=torch.float32)
        
        advantages = torch.tensor(advantages, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        
        
        entropy_values = []
        policy_losses = []
        value_losses = []
        for _ in range(self.n_epochs):
            indices = torch.randperm(len(states))
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
        
                action_logits, state_values = self.q_network(batch_states)
                
                new_distribution = torch.distributions.Categorical(logits=action_logits)
                new_log_probs = new_distribution.log_prob(batch_actions)
                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                
                clipped_objective = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
            
                policy_loss_1 = ratios * batch_advantages
                policy_loss_2 = clipped_objective * batch_advantages
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
            
                value_loss = torch.nn.functional.mse_loss(state_values.squeeze(-1), batch_returns)
                entropy_loss = new_distribution.entropy().mean()
                
                total_loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy_loss
                
                entropy_values.append(entropy_loss.item())
                
                self.loss_log.append(total_loss.item())
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                
                
                
                self.optimiser.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5)
                self.optimiser.step()
        self.entropy_log.append(np.mean(entropy_values))
        self.policy_log.append(np.mean(policy_losses))
        self.value_log.append(np.mean(value_losses))
        self.rolloutBuffer.clear()
      
    def remember(self, state, action, reward, terminated, truncated, log_prob, state_value, next_state_value):
      experience = [state, action, reward, terminated, truncated, log_prob, state_value, next_state_value]
      self.rolloutBuffer.add(experience)

    def evaluate_model(self, episodes, env): #added this to make the eval file work with ppo as well. Not sure if choose action needs to be changed to turn off exploration?
            self.q_network.eval()
    
            observation, info = env.reset()
            episode = 1
            total_reward = 0
            done = False
            rewards = []
    
            while episode < episodes + 1:
                
                state = self.preprocess_observation_grayscale(observation)
                action = self.choose_action(state)
    
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
    
                observation = next_observation
                total_reward += reward
    
                if done:
                    
                    observation, info = env.reset()
                    
                    episode += 1
                    rewards.append(total_reward)
                    total_reward = 0
                    done = False
    
            env.close()
            
            return rewards
    
def zipExperience(batch):
  states, actions, rewards, terminated, truncated, old_log_probs, values, next_values = zip(*batch)
  states = torch.stack(states)
  actions = torch.tensor(actions, dtype = torch.long)
  old_log_probs = torch.stack(old_log_probs)
  rewards = torch.tensor(rewards, dtype = torch.float32)
  values = torch.stack(values)
  terminated = torch.tensor(terminated, dtype = torch.float32)
  truncated = torch.tensor(truncated, dtype = torch.float32)
  next_values = torch.tensor(next_values, dtype=torch.float32)
  return values, actions, rewards, terminated, truncated, old_log_probs, states, next_values