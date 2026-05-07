import numpy as np
import tensorflow as tf
from tensorflow import keras
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../Original_code'))
from Gridworld import Gridworld
import random
from collections import deque

# Suppress TF logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def build_model():
    model = keras.Sequential([
        keras.layers.Dense(150, activation='relu', input_shape=(64,)),
        keras.layers.Dense(100, activation='relu'),
        keras.layers.Dense(4, activation='linear')
    ])
    return model

model = build_model()
model2 = build_model()
model2.set_weights(model.get_weights())

loss_fn = keras.losses.MeanSquaredError()

lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=1e-3,
    decay_steps=1000,
    decay_rate=0.9
)

optimizer = keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)

gamma = 0.9
epsilon = 0.3

action_set = {
    0: 'u',
    1: 'd',
    2: 'l',
    3: 'r',
}

epochs = 500
losses = []
mem_size = 1000
batch_size = 200
replay = deque(maxlen=mem_size)
max_moves = 50
sync_freq = 500
j = 0

print("Keras DQN Training started...")
@tf.function
def train_step(state1_batch, action_batch, reward_batch, state2_batch, done_batch, batch_size, gamma):
    Q2 = model2(state2_batch)
    Y = reward_batch + gamma * ((1.0 - done_batch) * tf.reduce_max(Q2, axis=1))
    
    with tf.GradientTape() as tape:
        Q1 = model(state1_batch)
        indices = tf.stack([tf.range(batch_size), action_batch], axis=1)
        X = tf.gather_nd(Q1, indices)
        loss = loss_fn(Y, X)
        
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

for i in range(epochs):
    game = Gridworld(size=4, mode='random')
    state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
    state1 = tf.convert_to_tensor(state1_, dtype=tf.float32)
    status = 1
    mov = 0
    while(status == 1):
        j += 1
        mov += 1
        qval = model(state1)
        qval_ = qval.numpy()
        if (random.random() < epsilon):
            action_ = np.random.randint(0,4)
        else:
            action_ = np.argmax(qval_)
            
        action = action_set[action_]
        game.makeMove(action)
        state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state2 = tf.convert_to_tensor(state2_, dtype=tf.float32)
        reward = game.reward()
        done = 1.0 if reward > 0 else 0.0
        exp = (state1_, action_, reward, state2_, done)
        replay.append(exp)
        state1 = state2
        
        if len(replay) > batch_size:
            minibatch = random.sample(replay, batch_size)
            state1_batch = tf.concat([s1 for (s1,a,r,s2,d) in minibatch], axis=0)
            action_batch = tf.constant([a for (s1,a,r,s2,d) in minibatch], dtype=tf.int32)
            reward_batch = tf.constant([r for (s1,a,r,s2,d) in minibatch], dtype=tf.float32)
            state2_batch = tf.concat([s2 for (s1,a,r,s2,d) in minibatch], axis=0)
            done_batch = tf.constant([d for (s1,a,r,s2,d) in minibatch], dtype=tf.float32)
            
            loss = train_step(state1_batch, action_batch, reward_batch, state2_batch, done_batch, batch_size, gamma)
            losses.append(loss.numpy())
            
            if j % sync_freq == 0:
                model2.set_weights(model.get_weights())
                
        if reward != -1 or mov > max_moves:
            status = 0
            mov = 0

print("Training finished!")

def test_model(model, mode='static', display=True):
    i = 0
    test_game = Gridworld(mode=mode)
    state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
    state = tf.convert_to_tensor(state_, dtype=tf.float32)
    status = 1
    while(status == 1):
        qval = model(state)
        qval_ = qval.numpy()
        action_ = np.argmax(qval_)
        action = action_set[action_]
        test_game.makeMove(action)
        state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
        state = tf.convert_to_tensor(state_, dtype=tf.float32)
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
print("Keras DQN Results - Games played: {0}, # of wins: {1}".format(max_games,wins))
print("Win percentage: {}%".format(100.0*win_perc))
