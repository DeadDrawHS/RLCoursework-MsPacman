from collections import deque
import random


#collecting states, actions, rewards, done flags, log probabilities, state values predicted by the critic, and advantages for each step in an episode

class rolloutBuffer:

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, experience):
        self.memory.append(experience)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def get_all(self):
        return list(self.memory)
      
    def clear(self):
        self.memory.clear()
    
    def __len__(self):
        return len(self.memory)
