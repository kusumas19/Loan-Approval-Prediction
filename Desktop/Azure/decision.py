# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
data = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\veh.csv", encoding='latin1')

# Step 3: Handle missing values
data = data.dropna()

# Step 4: Features (X) and Target (y)
X = data.drop('fuel', axis=1)
y = data['fuel']

# Step 5: Convert categorical data to numeric
X = pd.get_dummies(X)

# Step 6: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Create Decision Tree Classifier
model = DecisionTreeClassifier(criterion='gini', max_depth=3)

# Step 8: Train model
model.fit(X_train, y_train)

# Step 9: Predict
y_pred = model.predict(X_test)

# Step 10: Evaluate using Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)