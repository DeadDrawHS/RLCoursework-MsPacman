import sys
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import ale_py
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from PPO.PPO_Parallel.agent import Agent
from customEnvironment import PacmanRewardWrapper
from PPO.plotting import plot_training


EVIDENCE_DIR = Path(__file__).resolve().parent / "Evidence"


def make_environment(env_index):
    env = gym.make(
        "ALE/MsPacman-v5",
        render_mode="rgb_array",
        mode=2,
        difficulty=0,
        frameskip=1,
    )

    env = gym.wrappers.AtariPreprocessing(
        env,
        grayscale_obs=True,
        frame_skip=4,
        screen_size=84,
    )
    env = PacmanRewardWrapper(
        env,
        death_penalty=-2,
        time_penalty=0,
        max_deaths=3,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(EVIDENCE_DIR / "Videos" / f"env_{env_index}"),
        episode_trigger=lambda episode_id: episode_id % 50 == 0,
        name_prefix="pacman_ppo_parallel",
    )
    return env


def preprocess_observation(observation):
    return torch.as_tensor(np.asarray(observation), dtype=torch.float32) / 255.0


def main():
    num_envs = 4
    total_timesteps = 1_000_000
    rollout_steps = 512

    envs = AsyncVectorEnv(
        [partial(make_environment, env_index) for env_index in range(num_envs)],
        autoreset_mode=AutoresetMode.DISABLED,
    )
    agent = Agent(envs)

    history = {
        "episode_steps": [],
        "episode_rewards": [],
        "episode_lengths": [],
        "update_steps": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
    }

    episode_rewards = np.zeros(num_envs, dtype=np.float64)
    episode_lengths = np.zeros(num_envs, dtype=np.int64)
    previous_deaths = np.zeros(num_envs, dtype=np.int64)
    current_episode = 0
    last_plotted_episode = 0
    total_steps = 0

    try:
        observations, _ = envs.reset(seed=3)

        while total_steps < total_timesteps:
            rollout_started = time.time()
            remaining_vector_steps = (
                total_timesteps - total_steps + num_envs - 1
            ) // num_envs
            steps_to_collect = min(rollout_steps, remaining_vector_steps)

            for _ in range(steps_to_collect):
                states = preprocess_observation(observations)
                actions, log_probs, state_values = agent.choose_action(states)
                next_observations, rewards, terminated, truncated, infos = envs.step(actions)
                total_steps += num_envs

                next_states = preprocess_observation(next_observations)
                next_state_values = agent.get_values(next_states)

                life_lost = infos["deaths"] > previous_deaths
                training_rewards = np.where(life_lost, -5.0, np.sign(rewards))
                previous_deaths = infos["deaths"].copy()
                agent.remember(
                    states,
                    actions,
                    training_rewards,
                    terminated,
                    truncated,
                    log_probs,
                    state_values,
                    next_state_values,
                )

                episode_rewards += rewards
                episode_lengths += 1
                done = terminated | truncated

                for env_index in np.flatnonzero(done):
                    current_episode += 1
                    episode_reward = episode_rewards[env_index]
                    episode_length = episode_lengths[env_index]

                    #print(
                        #f"Episode {current_episode}: "
                        #f"Reward={episode_reward:.2f}, Length={episode_length}"
                    #)

                    history["episode_steps"].append(total_steps)
                    history["episode_rewards"].append(episode_reward)
                    history["episode_lengths"].append(episode_length)
                    episode_rewards[env_index] = 0.0
                    episode_lengths[env_index] = 0

                if np.any(done):
                    next_observations, _ = envs.reset(
                        options={"reset_mask": done}
                    )
                    previous_deaths[done] = 0

                observations = next_observations

            previous_updates = len(agent.policy_log)
            agent.learn()

            if len(agent.policy_log) > previous_updates:
                history["update_steps"].append(total_steps)
                history["policy_loss"].append(agent.policy_log[-1])
                history["value_loss"].append(agent.value_log[-1])
                history["entropy"].append(agent.entropy_log[-1])

            if current_episode >= last_plotted_episode + 20:
                plot_training(
                    history,
                    path=str(EVIDENCE_DIR / "Plots" / "training_progress.png"),
                    window=20,
                )
                last_plotted_episode = (current_episode // 20) * 20

          #  print(
                #f"Training steps: {total_steps}/{total_timesteps} | "
                #f"Rollout time: {time.time() - rollout_started:.2f}s"
            #)

        plot_training(
            history,
            path=str(EVIDENCE_DIR / "Plots" / "training_progress.png"),
            window=20,
        )
    finally:
        envs.close()


if __name__ == "__main__":
    main()
