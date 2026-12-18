
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


df = pd.read_csv("PCA_Lab_Dataset_FINAL.csv")

print("First Five Records:")
print(df.head())


X = df[['Feature_1', 'Feature_2', 'Feature_3',
        'Feature_4', 'Feature_5', 'Feature_6']]

y = df['Category']

print("Input Features:")
print(X.head())

print("Target Variable:")
print(y.head())


print("Number of Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()


print("Missing Values:")
print(df.isnull().sum())


X = X.fillna(X.median())
y = y.fillna(y.mode()[0])


print("Category Distribution:")
print(y.value_counts())


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)


print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("Total Explained Variance:")
print(sum(pca.explained_variance_ratio_))


pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])

pca_df['Category'] = y.values


plt.figure(figsize=(8, 6))

sns.scatterplot(data=pca_df, x='PC1', y='PC2',
                hue='Category', palette='Set1')

plt.title("PCA - Principal Component Analysis")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Category")
plt.show()
