import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#chargement du dataset 
df = sns.load_dataset('titanic')

#print(df.head())
#print(df.tail())
print(df.info())

print(df.isnull().sum())

df['age'].fillna(df['age'].median(),inplace=True)
print(df.isnull().sum())

df['embarked'].fillna(df['embarked'].mode()[0],inplace=True)
print(df.isnull().sum())

df.drop(columns=['deck', 'embark_town', 'alive'],
inplace=True)
print(df.isnull().sum())

print(df.info())

df.drop(columns=['class', 'who', 'adult_male'],inplace=True)
print(df.info())

df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['embarked'] = df['embarked'].map({'S': 0, 'C': 1,'Q': 2})
df['alone'] = df['alone'].astype(int)

print(df.info())

sns.boxplot(x='pclass', y='age', data=df)
plt.title("Âge par classe!")
plt.show()