# Step 1: Imports
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Step 2: Load dataset
data = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\veh.csv", encoding='latin1')

# Step 3: Clean data
data = data.dropna()

# Step 4: Features & target
X = data.drop('fuel', axis=1)
y = data['fuel']

# Step 5: Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Step 6: Convert categorical features
X = pd.get_dummies(X)

# Step 7: Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Step 8: Convert to tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

# Step 9: Reshape for LSTM (samples, seq_len, features)
X = X.unsqueeze(1)

# Step 10: Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 11: Define LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]   # last timestep
        out = self.fc(out)
        return out

model = LSTMModel(X_train.shape[2], 50, len(np.unique(y)))

# Step 12: Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Step 13: Train
for epoch in range(10):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# Step 14: Evaluate
with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y_test).sum().item() / y_test.size(0)

print("LSTM Accuracy:", accuracy)