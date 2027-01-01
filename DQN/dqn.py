import sys
import os

# ALLOWS IMPORTING FROM Default_DQN FILE 
HERE = os.path.dirname(os.path.abspath(__file__))               
sys.path.insert(0, os.path.join(HERE, ".."))


from customEnvironment import PacmanRewardWrapper
from Default_DQN import environment_setup, Agent, plot_training, plot_training_detailed, save_model_weights, save_training_history

def main():
    env = environment_setup(return_videos=False)
    env = PacmanRewardWrapper(env, -20, -0.01, 3)
    agent = Agent(env.action_space.n)

    history, agent, steps = agent.train_model(agent, env, steps=500000)

    return history, agent, steps


if __name__ == "__main__":
    history, agent, steps = main()
    save_model_weights(agent, steps, "DQN") #use name of local folder ie "DQN"
    save_training_history(history, "DQN", steps)
    # plot_training(history=history, folder="Double_DQN", steps=steps, window=20)
    plot_training_detailed(history=history, folder="DQN", steps=steps, window=20)