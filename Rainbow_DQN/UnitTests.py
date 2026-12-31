import torch
from rainbow_dqn import Rainbow_DQN_Agent

agent = Rainbow_DQN_Agent(action_size=4)
device = agent.device
atoms = agent.q_network.num_atoms

# Two made-up, valid input distributions
next_dist = torch.full((2, atoms), 1 / atoms, device=device)
rewards = torch.tensor([1.0, -2.0], device=device)
dones = torch.tensor([0.0, 1.0], device=device)
discounts = torch.tensor([0.99**3, 0.99], device=device)

projected = agent.project_q_value_distribution(
    next_dist, rewards, dones, discounts,
    agent.q_network.v_min, agent.q_network.v_max,
)

assert projected.shape == (2, atoms)
torch.testing.assert_close(
    projected.sum(dim=1),
    torch.ones(2, device=device),
    atol=1e-5,
    rtol=1e-5,
)
print("Projection shape and probability sums are correct.")