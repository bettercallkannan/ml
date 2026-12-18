
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix


df = pd.read_excel("Naive_Bayes_Dataset.xlsx", sheet_name="Naive_Bayes_Dataset")

print("First Five Records:")
print(df.head())


X = df[['Study_Hours_Per_Day', 'Attendance_Percent',
        'Assignment_Score_Percent', 'Previous_Marks_Percent']]

y = df['Result']

print("Input Features:")
print(X.head())

print("Target Variable:")
print(y.head())


print("Number of Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()


print("Missing Values:")
print(df.isnull().sum())


print("Class Distribution:")
print(y.value_counts())


print("Prior Probabilities:")

prior = y.value_counts(normalize=True)

print(prior)


X = df[['Study_Hours_Per_Day', 'Attendance_Percent',
        'Assignment_Score_Percent', 'Previous_Marks_Percent']]

y = df['Result']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = GaussianNB()

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("Confusion Matrix:")
print(cm)


plt.figure(figsize=(6, 4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(len(model.classes_)), model.classes_)
plt.yticks(range(len(model.classes_)), model.classes_)

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.colorbar()
plt.show()


new_student = pd.DataFrame({
    'Study_Hours_Per_Day': [5],
    'Attendance_Percent': [85],
    'Assignment_Score_Percent': [80],
    'Previous_Marks_Percent': [75]
})

prediction = model.predict(new_student)

print("Predicted Result:", prediction[0])
