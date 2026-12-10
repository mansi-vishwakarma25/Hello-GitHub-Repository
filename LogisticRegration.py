import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = sns.load_dataset("titanic")
print(df.head())

print(df.columns)
print(df.info())

df.drop(["deck", "embark_town", "alive", "class", "who", "adult_male" ], axis=1, inplace=True)
print(df.info())

df["age"].fillna(df["age"].mean(), inplace=True)
df.dropna(subset=["embarked"], inplace=True)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

print(df.head())

df['sex'] = le.fit_transform(df['sex'])
df["embarked"] = le.fit_transform(df["embarked"]) # S=2, C=0, Q=1

print(df.isnull().sum())

X = df.drop("survived", axis=1)
y = df["survived"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train,y_train)
print(X_train.isnull().sum())

y_pred = model.predict(X_test)
y_pred

y_test

from sklearn.metrics import accuracy_score, confusion_matrix , classification_report
accuracy_score(y_test,y_pred)

confusion_matrix(y_test,y_pred)
print(classification_report(y_test,y_pred))
print(df)



