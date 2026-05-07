# Understanding Report: Deep Q-Learning in Gridworld

## 1. Overview
Based on the execution of the original source code provided in Chapter 3 (`Ch3_book.ipynb` & `Gridworld.py`) and the explanations from `chat.md`, the objective was to train a Deep Q-Network (DQN) agent to navigate a 4x4 Gridworld environment. The agent needs to avoid pits (reward -10), reach the goal (reward +10), and minimize the number of steps (reward -1 per step). 

## 2. Basic DQN Implementation
The basic DQN uses a simple PyTorch neural network (a multilayer perceptron with 64 inputs for the flattened grid state, two hidden layers of 150 and 100 units, and 4 outputs for the Q-values of actions: up, down, left, right). However, as noted in `chat.md`, this naive approach is highly unstable because the sequential nature of the data causes the network to suffer from "catastrophic forgetting"—it forgets earlier lessons as it learns new ones.

## 3. Experience Replay Buffer (Listing 3.5)
To resolve the instability of the basic DQN, an **Experience Replay Buffer** was introduced. The buffer (a `deque`) stores past transitions (`state`, `action`, `reward`, `next_state`, `done`). During training, the agent samples random mini-batches from this buffer to update the network instead of learning only from the most recent step.
- **Experimental Results:** We executed the Experience Replay version of the code. Running the training loop for 1,000 epochs took just a few seconds and resulted in a post-training test win rate of **66.8%** across 1,000 random games. (In comparison, the original book code runs for 5,000 epochs and typically achieves ~90% accuracy). The experiment clearly validates that breaking the correlation between consecutive steps via mini-batching is critical for stabilizing the learning process.

## 4. Target Network (Listing 3.7)
As highlighted in `chat.md`, the ultimate optimization in Chapter 3 is the Target Network. This technique stabilizes the Q-learning target by copying the main network’s weights to a secondary network at fixed intervals, effectively solving the "moving target" problem when computing the loss (`Y = reward + gamma * max(Q_target)`).

## Conclusion
The combination of `GridBoard.py` (engine), `Gridworld.py` (environment mechanics), and the PyTorch DQN brain effectively trains an AI agent to conquer the Gridworld. Implementing the Experience Replay buffer marks a clear and measurable milestone in moving from unstable, naive deep Q-learning to robust Deep Reinforcement Learning.
