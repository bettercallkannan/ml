
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix


df = pd.read_excel("Decision_Tree_Dataset.xlsx", sheet_name="Decision_Tree_Dataset")

print("First Five Records:")
print(df.head())


print("Number of Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

print("Dataset Shape:", df.shape)


print("Missing Values:")
print(df.isnull().sum())


print("Class Distribution:")
print(df['Result'].value_counts())


counts = df['Result'].value_counts()
gini = 1 - sum((counts / len(df)) ** 2)

print("Gini Impurity:", gini)


X = df.drop('Result', axis=1)
y = df['Result']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = DecisionTreeClassifier(criterion='gini', random_state=42)

model.fit(X_train, y_train)


plt.figure(figsize=(15, 8))
plot_tree(model, feature_names=X.columns,
          class_names=model.classes_, filled=True)

plt.title("Decision Tree Classification")
plt.show()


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
