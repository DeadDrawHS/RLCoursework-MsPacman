#for each trained agent, init agent class, load trained model weights, 
#set to eval, turn off exploration, load base env no wrapper
#run on 30 episodes, collect metrics ie mean, stddev

import sys
import os

# ALLOWS IMPORTING FROM Default_DQN FILE 
HERE = os.path.dirname(os.path.abspath(__file__))               
sys.path.insert(0, os.path.join(HERE, ".."))

from Default_DQN import environment_setup, Agent
from Double_DQN.double_dqn import Double_DQN_Agent
from Duelling_DQN.duelling_dqn import Duelling_DQN_Agent
from N_Step.n_step_dqn import N_Step_Agent
from Noisy_DQN.noisy_dqn import NoisyAgent
from DIST_RL.distributional_rl import C51Agent
from Rainbow_DQN.rainbow_dqn import Rainbow_DQN_Agent
from PPO.agent import PPO_Agent

import torch
import numpy as np
import csv



# from pathlib import Path

# MODELS_DIR = Path(__file__).resolve().parent

MODEL_CONFIGS = {
    "DQN": {
        "class": Agent,
        "weights": "DQN/Model_Weights/DQN_500000_Steps.pth", #
    },
    "Double_DQN": {
        "class": Double_DQN_Agent,
        "weights": "Double_DQN/Model_Weights/Double_DQN_500000_Steps.pth", #
    },
    "Duelling_DQN": {
        "class": Duelling_DQN_Agent,
        "weights": "Duelling_DQN/Model_Weights/Duelling_DQN_500000_Steps.pth", #
    },
    "N_Step": {
        "class": N_Step_Agent,
        "weights": "N_Step/Model_Weights/N_Step_500000_Steps.pth", #
    },
    "Noisy_DQN": {
        "class": NoisyAgent,
        "weights": "Noisy_DQN/Model_Weights/Noisy_DQN_500000_Steps.pth", #
    },
    "C51": {
        "class": C51Agent,
        "weights": "DIST_RL/Model_Weights/C51_500000_Steps.pth",
    },
    "Rainbow": {
        "class": Rainbow_DQN_Agent,
        "weights": "Rainbow_DQN/Model_Weights/Rainbow_500000_Steps.pth",
    },
    "PPO": {
        "class": PPO_Agent,
        "weights": "PPO\Model_Weights\PPO_1000170_Steps.pth" #
    }
}

def load_agent(model_config, env):
    agent_class = model_config["class"]
    agent = agent_class(env.action_space.n)
    weights_path = model_config["weights"]

    state_dict = torch.load(
        weights_path,
        map_location=agent.device,
        weights_only=True
    )

    agent.q_network.load_state_dict(state_dict)

    # Evaluation mode
    agent.q_network.eval()

    return agent

def evaluate_all_models(model_configs, episodes):

    results = []

    for name, config in model_configs.items():

        print(f"\nEvaluating {name}...")

        # Fresh environment for each model
        env = environment_setup(return_videos=False)

        try:
            agent = load_agent(config, env)

            # Evaluate individual episodes
            episode_rewards, episode_lengths = agent.evaluate_model(
                episodes=episodes,
                env=env,
                return_episode_data=True
            )

            # Calculate metrics
            metrics = {
                "Agent": name,
                "Episodes": episodes,
                "Mean Reward": np.mean(episode_rewards),
                "Std Reward": np.std(episode_rewards, ddof=1),
                "Max Reward": np.max(episode_rewards),
                "Min Reward": np.min(episode_rewards),
                "Mean Episode Length": np.mean(episode_lengths)
            }

            results.append(metrics)

            print(
                f"Mean: {metrics['Mean Reward']:.2f} | "
                f"Std: {metrics['Std Reward']:.2f} | "
                f"Max: {metrics['Max Reward']:.2f} | "
                f"Min: {metrics['Min Reward']:.2f} | "
                f"Mean Length: {metrics['Mean Episode Length']:.2f}"
            )

        finally:
            env.close()

        del agent

    # Write results to CSV
    if results:
        with open("evaluation_results.csv", "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"\nResults saved to: evaluation_results.csv")

    return results

if __name__ == "__main__":
    results = evaluate_all_models(MODEL_CONFIGS, episodes=100)