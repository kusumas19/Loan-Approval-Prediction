import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

# ---------------------------
# Step 1: Define Environment
# ---------------------------
# Simple 1D world: agent moves from 0 → 5
goal = 5

def get_reward(state):
    if state == goal:
        return 1
    else:
        return -0.1

# ---------------------------
# Step 2: Define Q-Network
# ---------------------------
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 2)   # 2 actions: left, right
        )

    def forward(self, x):
        return self.fc(x)

model = DQN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# ---------------------------
# Step 3: Hyperparameters
# ---------------------------
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.95
episodes = 25

# ---------------------------
# Step 4: Training Loop
# ---------------------------
for episode in range(episodes):
    state = 0
    total_reward = 0

    for step in range(20):
        state_tensor = torch.FloatTensor([[state]])

        # Choose action (explore/exploit)
        if random.random() < epsilon:
            action = random.randint(0, 1)
        else:
            with torch.no_grad():
                action = torch.argmax(model(state_tensor)).item()

        # Action effect
        if action == 0:
            next_state = state - 1
        else:
            next_state = state + 1

        reward = get_reward(next_state)

        next_state_tensor = torch.FloatTensor([[next_state]])

        # Q-learning update
        target = reward + gamma * torch.max(model(next_state_tensor)).item()
        output = model(state_tensor)[0][action]

        loss = criterion(output, torch.tensor(target))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        state = next_state
        total_reward += reward

        if state == goal:
            break

    epsilon *= epsilon_decay
    print(f"Episode {episode+1}, Total Reward: {total_reward}")