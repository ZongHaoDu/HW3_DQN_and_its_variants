import numpy as np
import torch
import torch.nn.functional as F
import sys
import os
import copy
sys.path.append(os.path.join(os.path.dirname(__file__), '../Original_code'))
from Gridworld import Gridworld
import random

# --- Noisy Linear Layer ---
class NoisyLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, std_init=0.4):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        self.weight_mu = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        
        self.bias_mu = torch.nn.Parameter(torch.empty(out_features))
        self.bias_sigma = torch.nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.out_features))

    def _scale_noise(self, size):
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, input):
        if self.training:
            return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon, self.bias_mu + self.bias_sigma * self.bias_epsilon)
        else:
            return F.linear(input, self.weight_mu, self.bias_mu)

# --- Dueling Noisy DQN ---
class RainbowDQN(torch.nn.Module):
    def __init__(self, l1=64, l2=150, l3=100, l4=4):
        super(RainbowDQN, self).__init__()
        self.fc1 = torch.nn.Linear(l1, l2)
        # Value stream
        self.val_fc = NoisyLinear(l2, l3)
        self.val = NoisyLinear(l3, 1)
        # Advantage stream
        self.adv_fc = NoisyLinear(l2, l3)
        self.adv = NoisyLinear(l3, l4)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        val = self.val(F.relu(self.val_fc(x)))
        adv = self.adv(F.relu(self.adv_fc(x)))
        return val + (adv - adv.mean(dim=1, keepdim=True))
        
    def reset_noise(self):
        self.val_fc.reset_noise()
        self.val.reset_noise()
        self.adv_fc.reset_noise()
        self.adv.reset_noise()

model = RainbowDQN()
model2 = copy.deepcopy(model)
model2.load_state_dict(model.state_dict())

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
gamma = 0.9

# Action mapping
action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}

# Training params
epochs = 2000
mem_size = 1000
batch_size = 200
max_moves = 50
sync_freq = 500

# PER params
alpha = 0.6
beta = 0.4
beta_increment = 0.001
epsilon_per = 1e-5

# Buffers
replay = []
priorities = []
n_step_buffer = []
n_step = 3

j = 0
losses = []

def get_n_step_transition(n_step_buffer, gamma):
    # n_step_buffer contains tuples: (state, action, reward, next_state, done)
    R = 0
    for i in range(len(n_step_buffer)):
        R += (gamma ** i) * n_step_buffer[i][2]
    
    state = n_step_buffer[0][0]
    action = n_step_buffer[0][1]
    next_state = n_step_buffer[-1][3]
    done = n_step_buffer[-1][4]
    
    return state, action, R, next_state, done

print("Rainbow DQN Training started...")
for i in range(epochs):
    game = Gridworld(size=4, mode='random')
    state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
    state1 = torch.from_numpy(state1_).float()
    status = 1
    mov = 0
    n_step_buffer.clear()
    
    while(status == 1):
        j += 1
        mov += 1
        
        # No epsilon-greedy needed due to NoisyLinear
        model.reset_noise()
        qval = model(state1)
        action_ = torch.argmax(qval).item()
        action = action_set[action_]
        
        game.makeMove(action)
        state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state2 = torch.from_numpy(state2_).float()
        reward = game.reward()
        done = True if reward > 0 else False
        
        n_step_buffer.append((state1, action_, reward, state2, done))
        if len(n_step_buffer) == n_step:
            exp = get_n_step_transition(n_step_buffer, gamma)
            # PER: Assign max priority to new experiences
            max_prio = max(priorities) if len(priorities) > 0 else 1.0
            
            if len(replay) < mem_size:
                replay.append(exp)
                priorities.append(max_prio)
            else:
                idx = j % mem_size
                replay[idx] = exp
                priorities[idx] = max_prio
            
            n_step_buffer.pop(0)
        
        state1 = state2
        
        if len(replay) >= batch_size:
            # PER Sampling
            prios = np.array(priorities)
            probs = prios ** alpha
            probs /= probs.sum()
            
            indices = np.random.choice(len(replay), batch_size, p=probs)
            minibatch = [replay[idx] for idx in indices]
            
            # Importance Sampling weights
            total = len(replay)
            weights = (total * probs[indices]) ** (-beta)
            weights /= weights.max()
            weights = torch.tensor(weights, dtype=torch.float32)
            
            beta = min(1.0, beta + beta_increment)
            
            state1_batch = torch.cat([s1 for (s1,a,r,s2,d) in minibatch])
            action_batch = torch.tensor([a for (s1,a,r,s2,d) in minibatch])
            reward_batch = torch.tensor([r for (s1,a,r,s2,d) in minibatch], dtype=torch.float32)
            state2_batch = torch.cat([s2 for (s1,a,r,s2,d) in minibatch])
            done_batch = torch.tensor([d for (s1,a,r,s2,d) in minibatch], dtype=torch.float32)
            
            model.reset_noise()
            model2.reset_noise()
            
            Q1 = model(state1_batch)
            
            # Double DQN Logic
            with torch.no_grad():
                Q1_next = model(state2_batch)
                action_next = torch.argmax(Q1_next, dim=1)
                Q2_next = model2(state2_batch)
            Q_target_max = Q2_next.gather(dim=1, index=action_next.unsqueeze(dim=1)).squeeze()
            
            Y = reward_batch + (gamma ** n_step) * ((1 - done_batch) * Q_target_max)
            X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(dim=1)).squeeze()
            
            # TD Error for updating priorities
            td_errors = torch.abs(Y - X).detach().numpy()
            for idx, e in zip(indices, td_errors):
                priorities[idx] = e + epsilon_per
                
            loss = (weights * F.mse_loss(X, Y.detach(), reduction='none')).mean()
            
            optimizer.zero_grad()
            loss.backward()
            losses.append(loss.item())
            # Gradient clipping to stabilize Noisy Nets
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if j % sync_freq == 0:
                model2.load_state_dict(model.state_dict())

        if reward != -1 or mov > max_moves:
            status = 0
            mov = 0
            
    # Process remaining elements in n_step_buffer when game ends
    while len(n_step_buffer) > 0:
        exp = get_n_step_transition(n_step_buffer, gamma)
        max_prio = max(priorities) if len(priorities) > 0 else 1.0
        if len(replay) < mem_size:
            replay.append(exp)
            priorities.append(max_prio)
        else:
            idx = j % mem_size
            replay[idx] = exp
            priorities[idx] = max_prio
        n_step_buffer.pop(0)

print("Training finished!")
model.eval()

def test_model(model, mode='static', display=True):
    i = 0
    test_game = Gridworld(mode=mode)
    state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
    state = torch.from_numpy(state_).float()
    status = 1
    while(status == 1):
        with torch.no_grad():
            qval = model(state)
        qval_ = qval.numpy()
        action_ = np.argmax(qval_)
        action = action_set[action_]
        test_game.makeMove(action)
        state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
        state = torch.from_numpy(state_).float()
        reward = test_game.reward()
        if reward != -1:
            if reward > 0:
                status = 2
            else:
                status = 0
        i += 1
        if (i > 15):
            break
            
    win = True if status == 2 else False
    return win

max_games = 1000
wins = 0
for i in range(max_games):
    win = test_model(model, mode='random', display=False)
    if win:
        wins += 1
win_perc = float(wins) / float(max_games)
print("Rainbow DQN Results - Games played: {0}, # of wins: {1}".format(max_games,wins))
print("Win percentage: {}%".format(100.0*win_perc))
