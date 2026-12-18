
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("DatasetLR.csv")

print(df.head())
print(df.shape)
print(df.info())


print("Missing Values:")
print(df.isnull().sum())


correlation = df.corr()

print("Correlation Matrix:")
print(correlation)


sns.scatterplot(data=df, x="Study_Hours", y="Exam_Score")
plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.show()


X = df[['Study_Hours', 'Sleep_Hours', 'Attendance',
        'Previous_Score', 'Assignments_Completed']]

y = df['Exam_Score']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)


y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


new_student = pd.DataFrame({
    'Study_Hours': [5],
    'Sleep_Hours': [7],
    'Attendance': [85],
    'Previous_Score': [75],
    'Assignments_Completed': [80]
})

prediction = model.predict(new_student)

print("Predicted Exam Score:", prediction[0])
