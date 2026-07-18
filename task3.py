import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.utils import resample

np.random.seed(42)

n = 10000

amount = np.random.exponential(80, n)
time = np.random.randint(0, 86400, n)
distance = np.random.normal(15, 8, n)
merchant_score = np.random.uniform(0, 1, n)
device_score = np.random.uniform(0, 1, n)
international = np.random.randint(0, 2, n)
online = np.random.randint(0, 2, n)

fraud_probability = (
    (amount > 300).astype(int) * 0.3 +
    (international == 1) * 0.25 +
    (online == 1) * 0.2 +
    (merchant_score < 0.3) * 0.15 +
    (device_score < 0.3) * 0.1
)

fraud = (np.random.rand(n) < fraud_probability * 0.15).astype(int)

df = pd.DataFrame({
    "Amount": amount,
    "Time": time,
    "Distance": distance,
    "MerchantScore": merchant_score,
    "DeviceScore": device_score,
    "International": international,
    "Online": online,
    "Fraud": fraud
})

majority = df[df.Fraud == 0]
minority = df[df.Fraud == 1]

minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

balanced = pd.concat([majority, minority_upsampled])

X = balanced.drop("Fraud", axis=1)
y = balanced["Fraud"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report")
print(classification_report(y_test, y_pred))