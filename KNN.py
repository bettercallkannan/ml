
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


df = pd.read_excel("KNN_Dataset.xlsx", sheet_name="KNN_Dataset")

print("First Five Records:")
print(df.head())


X = df[['RAM_GB', 'Storage_GB', 'Battery_mAh', 'Camera_MP']]
y = df['Category']

print("Input Features:")
print(X.head())

print("Target Variable:")
print(y.head())


print("Number of Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()


print("Missing Values:")
print(df.isnull().sum())


print("Category Distribution:")
print(df['Category'].value_counts())


X = df[['RAM_GB', 'Storage_GB', 'Battery_mAh', 'Camera_MP']]
y = df['Category']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("Confusion Matrix:")
print(cm)


plt.figure(figsize=(6, 4))
plt.imshow(cm, cmap='Blues')
plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.xticks(range(len(model.classes_)), model.classes_)
plt.yticks(range(len(model.classes_)), model.classes_)

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.colorbar()
plt.show()


new_phone = pd.DataFrame({
    'RAM_GB': [8],
    'Storage_GB': [128],
    'Battery_mAh': [5000],
    'Camera_MP': [64]
})

new_phone_scaled = scaler.transform(new_phone)

prediction = model.predict(new_phone_scaled)

print("Predicted Smartphone Category:", prediction[0])
