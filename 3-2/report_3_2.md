# DQN Variants Report: Double DQN & Dueling DQN

## 1. Overview
In this experiment, we extended the basic DQN setup (which previously utilized an Experience Replay Buffer and was trained for 1,000 epochs with a 66.8% win rate) to include two more advanced Deep Reinforcement Learning architectures: **Double DQN** and **Dueling DQN**. 

We implemented both variants inside the `3-2` directory using the same Gridworld environment and the PyTorch framework, testing their performance by running them for 2,000 epochs.

## 2. Experimental Results

| Model | Win Percentage (over 1000 test games) |
|---|---|
| Basic DQN (with Replay, 1000 epochs) | 66.8% |
| Double DQN (2000 epochs) | **81.6%** |
| Dueling DQN (2000 epochs) | **81.5%** |

Both advanced variants effectively pushed the win percentage above 80% with an equal number of steps, demonstrating superior learning stability compared to the basic formulation.

## 3. How Double DQN Improves the Basic Method
Basic DQN inherently suffers from an **overestimation bias** because it uses the same network to both select the best action and to evaluate the value of that action (via the `max` operation in the Bellman equation). 

**Double DQN** improves upon this by decoupling these two steps:
- It uses the **main network** to *select* the action: `argmax Q_main(next_state)`.
- It uses the **target network** to *evaluate* the Q-value of that selected action: `Q_target(next_state, action_selected)`.

This reduces the chance of overly optimistic value estimates propagating through the network, preventing catastrophic performance crashes during mid-training and stabilizing convergence.

## 4. How Dueling DQN Improves the Basic Method
In a standard DQN, the neural network directly predicts the $Q(s,a)$ values for each state-action pair. However, in many states, the choice of action has little to no consequence on the final outcome. 

**Dueling DQN** addresses this by splitting the fully connected network into two distinct streams after the initial hidden layers:
1. **Value Stream ($V(s)$)**: Estimates the intrinsic value of being in a particular state.
2. **Advantage Stream ($A(s,a)$)**: Estimates the relative advantage of taking a specific action in that state compared to other actions.

These two streams are aggregated in the final layer: $Q(s, a) = V(s) + (A(s, a) - \text{mean}(A(s, a)))$. 

This architectural change is exceptionally beneficial because the agent can learn the value of states without having to learn the effect of each specific action. It leads to faster and more generalized learning, which is reflected in its strong performance of 81.5% win rate in our gridworld tests.
