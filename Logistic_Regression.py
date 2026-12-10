import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import ( accuracy_score, confusion_matrix, classification_report)

# dataset
data = {
    "Study_Hours": [
        1, 2, 1.5, 3, 2.5, 4, 5, 6, 5.5, 7,
        1, 2, 3, 4, 6, 7, 8, 2.5, 5, 8
    ],
    "Attendance": [
        40, 50, 45, 60, 55, 75, 80, 90, 85, 95,
        35, 48, 65, 70, 88, 92, 98, 52, 78, 96
    ],
    "Result": [
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 0, 1, 1
    ]
}

df = pd.DataFrame(data)

# Separate features and target
X = df[["Study_Hours", "Attendance"]]
y = df["Result"]

# train-test and splilt
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression (Model traiing)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Predict test labels and probabilities
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Evalution
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Predict a new student
new_student = pd.DataFrame(
    [[5, 82]],
    columns=["Study_Hours", "Attendance"]
)
new_scaled = scaler.transform(new_student)

probability = model.predict_proba(new_scaled)[0, 1]
prediction = model.predict(new_scaled)[0]

print("Pass Probability:", probability)
print("Prediction:", "Pass" if prediction == 1 else "Fail")

# decision boundary(Visualization)
xx, yy = np.meshgrid(
    np.linspace(X.Study_Hours.min()-1,
                X.Study_Hours.max()+1, 200),
    np.linspace(X.Attendance.min()-5,
                X.Attendance.max()+5, 200)
)
grid = pd.DataFrame({
    "Study_Hours": xx.ravel(),
    "Attendance": yy.ravel()
})

probs = model.predict_proba(
    scaler.transform(grid)
)[:, 1].reshape(xx.shape)

plt.figure(figsize=(6, 3))

plt.contourf(
    xx, yy, probs,
    levels=np.linspace(0, 1, 11),
    cmap="coolwarm", alpha=0.35
)

plt.contour(
    xx, yy, probs,
    levels=[0.5], colors="black"
)

plt.scatter(
    X.Study_Hours, X.Attendance,
    c=y, cmap="coolwarm",
    edgecolors="black", s=80
)

plt.colorbar(label="Probability of Pass")
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Logistic Regression Decision Boundary")
plt.show()

