# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 2: Load dataset
file_path = r"C:\Users\HP\OneDrive\Desktop\veh.csv"# 🔁 replace with your file name
df = pd.read_csv(file_path, encoding='latin1')

# Step 3: Display dataset info
print("First 5 rows:\n", df.head())
print("\nColumns:\n", df.columns)

# Step 4: Handle missing values
df = df.dropna()

# Step 5: Select features (IMPORTANT)
# 🔴 Replace with your actual column names
X = df[['price']]     # independent variable
y = df['mileage']      # dependent variable

# Step 6: Create model
model = LinearRegression()

# Step 7: Train model
model.fit(X, y)

# Step 8: Predict
y_pred = model.predict(X)

# Step 9: Results
print("\nResults:")
print("Slope (Coefficient):", model.coef_)
print("Intercept:", model.intercept_)
# Step 10: Plot graph
plt.scatter(X, y, color='blue', label="Actual Data")
plt.plot(X, y_pred, color='red', label="Regression Line")
plt.xlabel("X (Independent Variable)")
plt.ylabel("y (Dependent Variable)")
plt.title("Linear Regression Model")
plt.legend()
plt.show()