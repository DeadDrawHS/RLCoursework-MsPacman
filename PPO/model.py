import torch
import torch.nn as nn
import torch.nn.functional as F

class PPO(nn.Module):

    def __init__(self, env):
        super().__init__()
        self.env = env
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        #self.fc2 = nn.Linear(512, 5)
        
        self.actorHead = nn.Linear(512, env.action_space.n)
        self.criticHead = nn.Linear(512, 1)

    def forward(self, x):

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        x = self.adaptive_pool(x)

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        
        action_logits = self.actorHead(x)
        state_value = self.criticHead(x)

        return action_logits, state_value

