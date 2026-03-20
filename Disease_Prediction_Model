# =====================================
# DISEASE PREDICTION MODEL (COMPLETE)
# =====================================

# 🔹 Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report

# 🔹 Load dataset (Breast Cancer)
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("Dataset shape:", X.shape)

# 🔹 Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 🔹 Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True)
}

# 🔹 Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

# 🔹 Use best model (Random Forest)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 🔹 User input prediction
print("\n🔍 Enter Patient Data:")

# For simplicity, take first 3 features
f1 = float(input("Enter Feature 1: "))
f2 = float(input("Enter Feature 2: "))
f3 = float(input("Enter Feature 3: "))

# Fill remaining features with average
avg_values = np.mean(X_train, axis=0)

new_data = avg_values.copy()
new_data[0] = f1
new_data[1] = f2
new_data[2] = f3

new_data = new_data.values.reshape(1, -1)

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("❌ Disease Detected")
else:
    print("✅ No Disease")
