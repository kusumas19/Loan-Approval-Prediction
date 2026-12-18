# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
data = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\veh.csv", encoding='latin1')

# Step 3: Clean data
data = data.dropna()

# Step 4: Features & Target
X = data.drop('fuel', axis=1)
y = data['fuel']

# Step 5: Convert categorical
X = pd.get_dummies(X)

# Step 6: Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 8: Apply PCA
pca = PCA(n_components=5)   # reduce to 5 features
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# Step 9: Train SVM
model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# Step 10: Predict
y_pred = model.predict(X_test)

# Step 11: Accuracy
print("Accuracy after PCA:", accuracy_score(y_test, y_pred))