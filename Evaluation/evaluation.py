#for each trained agent, init agent class, load trained model weights, 
#set to eval, turn off exploration, load base env no wrapper
#run on 30 episodes, collect metrics ie mean, stddev

import sys
import json
from pathlib import Path

import gymnasium as gym

# ALLOWS IMPORTING FROM Default_DQN FILE 
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = PROJECT_ROOT / "Evaluation" / "Evidence" / "Videos"
BEST_RUN_DIR = PROJECT_ROOT / "Evaluation" / "Evidence" / "Best_Runs"
EVALUATION_SEED = 0
sys.path.insert(0, str(PROJECT_ROOT))

from Default_DQN import environment_setup, Agent
from Double_DQN.double_dqn import Double_DQN_Agent
from Duelling_DQN.duelling_dqn import Duelling_DQN_Agent
from N_Step.n_step_dqn import N_Step_Agent
from Noisy_DQN.noisy_dqn import NoisyAgent
from DIST_RL.distributional_rl import C51Agent, load_c51_agent
from Rainbow_DQN.rainbow_dqn import Rainbow_DQN_Agent
from PPO.agent import PPO_Agent
from PER.prioritized_experience_replay import PERAgent, load_per_agent

import torch
import numpy as np
import csv

MODEL_CONFIGS = {
    "PER": {
        "class": PERAgent,
        "weights": "PER/Model_Weights/PER_last.pth",
    },
    "DIST_RL": {
        "class": C51Agent,
        "weights": "DIST_RL/Model_Weights/DIST_RL_500000_Steps.pth",
    },
    "PPO": {
        "class": PPO_Agent,
        "weights": "PPO/Model_Weights/PPO_1000170_Steps.pth",
    },
    "DQN": {
        "class": Agent,
        "weights": "DQN/Model_Weights/DQN_500000_Steps.pth",
    },
    "Double_DQN": {
        "class": Double_DQN_Agent,
        "weights": "Double_DQN/Model_Weights/Double_DQN_500000_Steps.pth",
    },
    "Duelling_DQN": {
        "class": Duelling_DQN_Agent,
        "weights": "Duelling_DQN/Model_Weights/Duelling_DQN_500000_Steps.pth",
    },
    "N_Step": {
        "class": N_Step_Agent,
        "weights": "N_Step/Model_Weights/N_Step_500000_Steps.pth",
    },
    "Noisy_DQN": {
        "class": NoisyAgent,
        "weights": "Noisy_DQN/Model_Weights/Noisy_DQN_500000_Steps.pth",
    },
    "Rainbow": {
        "class": Rainbow_DQN_Agent,
        "weights": "Rainbow_DQN/Model_Weights/Rainbow_DQN_500000_Steps.pth",
    },
}

def get_agent_network(agent):
    network = getattr(agent, "q_network", None)
    if network is None:
        network = getattr(agent, "online_net", None)
    if network is None:
        raise TypeError(f"{type(agent).__name__} has no evaluation network")
    return network

def load_agent(model_config, env):
    agent_class = model_config["class"]
    weights_path = PROJECT_ROOT / model_config["weights"]

    if agent_class is PERAgent:
        agent = load_per_agent(
            str(weights_path),
            num_actions=env.action_space.n,
        )
    elif agent_class is C51Agent:
        agent = load_c51_agent(
            str(weights_path),
            num_actions=env.action_space.n,
        )
    else:
        if agent_class is PPO_Agent:
            agent = agent_class(env)
        else:
            agent = agent_class(env.action_space.n)

        device = getattr(agent, "device", torch.device("cpu"))
        state_dict = torch.load(
            weights_path,
            map_location=device,
            weights_only=True,
        )
        network = get_agent_network(agent)
        network.load_state_dict(state_dict)

    get_agent_network(agent).eval()

    return agent

def evaluate_agent(agent, episodes, env):
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0

    get_agent_network(agent).eval()

    rewards = []
    episode_lengths = []
    best_run = None
    total_reward = 0
    episode_length = 0
    episode_actions = []
    episode_index = 0

    observation, _ = env.reset(seed=EVALUATION_SEED + episode_index)
    while episode_index < episodes:
        if isinstance(agent, PPO_Agent):
            state = torch.as_tensor(
                np.asarray(observation),
                dtype=torch.float32,
            ).unsqueeze(0) / 255.0
            with torch.no_grad():
                action_logits, _ = agent.q_network(state)
                action = action_logits.argmax(dim=1).item()
        elif isinstance(agent, PERAgent):
            action = agent.select_action(observation, eval_mode=True)
        elif isinstance(agent, C51Agent):
            action = agent.select_action(observation, eval_mode=True)
        else:
            preprocess = getattr(agent, "preprocess_observation_grayscale", None)
            state = preprocess(observation) if preprocess else observation
            action = agent.choose_action(state)

        episode_actions.append(int(action))
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        episode_length += 1

        if terminated or truncated:
            rewards.append(total_reward)
            episode_lengths.append(episode_length)
            if best_run is None or total_reward > best_run["reward"]:
                best_run = {
                    "episode": episode_index + 1,
                    "seed": EVALUATION_SEED + episode_index,
                    "reward": total_reward,
                    "actions": episode_actions.copy(),
                }

            episode_index += 1
            total_reward = 0
            episode_length = 0
            episode_actions = []
            if episode_index < episodes:
                observation, _ = env.reset(seed=EVALUATION_SEED + episode_index)

    return rewards, episode_lengths, best_run

def record_best_run(name, best_run):
    env = environment_setup(return_videos=False)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    name_prefix = f"{name}_best_run"
    candidate_video = VIDEO_DIR / f"{name_prefix}-episode-0.mp4"
    best_video = VIDEO_DIR / f"{name}_best.mp4"
    if candidate_video.exists():
        candidate_video.unlink()

    video_env = None
    replay_reward = 0
    replay_terminated = False
    try:
        video_env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(VIDEO_DIR),
            episode_trigger=lambda episode_id: episode_id == 0,
            name_prefix=name_prefix,
        )
        observation, _ = video_env.reset(seed=best_run["seed"])
        for action_index, action in enumerate(best_run["actions"]):
            observation, reward, terminated, truncated, _ = video_env.step(action)
            replay_reward += reward
            if terminated or truncated:
                if action_index + 1 != len(best_run["actions"]):
                    raise RuntimeError("Best-run replay ended before all saved actions were used")
                replay_terminated = True
                break
        if not replay_terminated:
            raise RuntimeError("Best-run replay did not end after the saved actions")
    finally:
        if video_env is not None:
            video_env.close()
        else:
            env.close()

    if not candidate_video.is_file():
        raise FileNotFoundError(f"Best-run replay video was not created: {candidate_video}")
    candidate_video.replace(best_video)

    if not np.isclose(replay_reward, best_run["reward"]):
        print(
            f"Warning: {name} replay reward ({replay_reward}) differs from "
            f"the evaluated reward ({best_run['reward']})."
        )

    return best_video, replay_reward

def evaluate_all_models(model_configs, episodes):

    results = []

    for name, config in model_configs.items():

        print(f"\nEvaluating {name}...")
        env = environment_setup(return_videos=False)

        try:
            agent = load_agent(config, env)

            episode_rewards, episode_lengths, best_run = evaluate_agent(
                agent=agent,
                episodes=episodes,
                env=env,
            )
        finally:
            env.close()

        BEST_RUN_DIR.mkdir(parents=True, exist_ok=True)
        best_run_path = BEST_RUN_DIR / f"{name}_best.json"
        with best_run_path.open("w", encoding="utf-8") as file:
            json.dump(best_run, file)
        with best_run_path.open("r", encoding="utf-8") as file:
            saved_best_run = json.load(file)

        best_video, replay_reward = record_best_run(name, saved_best_run)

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
        print(
            f"Best episode {best_run['episode']} ({best_run['reward']:.2f}); "
            f"replay reward {replay_reward:.2f}; video: {best_video}"
        )
    #CSV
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