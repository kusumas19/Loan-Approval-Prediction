# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
file_path = r"C:\Users\HP\OneDrive\Desktop\veh.csv"
df = pd.read_csv(file_path, encoding='latin1')

# Remove missing values
df = df.dropna()

# Create classification target
df['expensive'] = (df['price'] > df['price'].mean()).astype(int)

# Select features (IMPORTANT)
X = df[['mileage', 'year', 'cylinders']]
y = df['expensive']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))