import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import LabelEncoder

# Step 1: Load dataset
data = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\veh.csv", encoding='latin1')

# Step 2: Clean
data = data.dropna()

# Step 3: Target
y = data['fuel']

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

num_classes = len(np.unique(y))

# Step 4: Q-table (states = rows, actions = classes)
Q = np.zeros((len(y), num_classes))

# Step 5: Parameters
alpha = 0.1
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.95
episodes = 50

# Step 6: Training
for episode in range(episodes):
    total_reward = 0

    for state in range(len(y)):

        # Choose action
        if random.random() < epsilon:
            action = random.randint(0, num_classes - 1)
        else:
            action = np.argmax(Q[state])

        # Reward
        if action == y[state]:
            reward = 1
        else:
            reward = -1

        # Update Q-table
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[state]) - Q[state, action]
        )

        total_reward += reward

    epsilon *= epsilon_decay
    print(f"Episode {episode+1}, Reward: {total_reward}")

# Step 7: Accuracy
correct = 0
for state in range(len(y)):
    pred = np.argmax(Q[state])
    if pred == y[state]:
        correct += 1

accuracy = correct / len(y)
print("RL Accuracy:", accuracy)