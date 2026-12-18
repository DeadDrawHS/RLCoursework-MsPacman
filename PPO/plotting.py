
import os
import matplotlib.pyplot as plt
import numpy as np


def plot_training(
    history,
    path="PPO/Evidence/Plots/training_progress.png",
    window=20
):
    print("Plotting training progress...")
    episode_steps = np.array(history["episode_steps"])
    rewards = np.array(history["episode_rewards"])
    #episode_lengths = np.array(history["episode_lengths"])

    update_steps = np.array(history["update_steps"])
    policy_loss = np.array(history["policy_loss"])
    value_loss = np.array(history["value_loss"])
    entropy = np.array(history["entropy"])

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # 1. Episode reward
    ax = axes[0, 0]
    if len(rewards) > 0:
        ax.plot(episode_steps, rewards, alpha=0.3, label="Episode reward")

        w = min(window, len(rewards))
        moving_avg = np.convolve(
            rewards, np.ones(w) / w, mode="valid"
        )
        ax.plot(
            episode_steps[w - 1:],
            moving_avg,
            linewidth=2,
            label=f"{w}-episode average"
        )

    ax.set_title("Episode Reward")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Reward")
    ax.legend()

    # 2. Episode length
    #ax = axes[0, 1]
    #if len(episode_lengths) > 0:
        #ax.plot(episode_steps, episode_lengths)
    #ax.set_title("Episode Length")
    #ax.set_xlabel("Environment steps")
    #ax.set_ylabel("Steps per episode")

    # 3. Policy loss
    ax = axes[1, 0]
    if len(policy_loss) > 0:
        ax.plot(update_steps, policy_loss)
    ax.set_title("Policy Loss")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Loss")

    # 4. Value loss
    ax = axes[1, 1]
    if len(value_loss) > 0:
        ax.plot(update_steps, value_loss)
    ax.set_title("Value Loss")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Loss")

    # 5. Policy entropy
    ax = axes[2, 0]
    if len(entropy) > 0:
        ax.plot(update_steps, entropy)
    ax.set_title("Policy Entropy")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Entropy")

    # Remove unused sixth plot
    fig.delaxes(axes[2, 1])

    fig.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
