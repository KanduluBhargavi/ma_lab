from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
path='/content/Crop_recommendation (1).csv'
df=pd.read_csv(path)
df.head()

df.isnull().sum()

df.duplicated().sum()

print(df.columns)

df = df.drop(['Unnamed: 8', 'Unnamed: 9'], axis=1)

X = df.drop('label', axis=1)
y = df['label']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.neighbors import KNeighborsClassifier
neigh=KNeighborsClassifier(n_neighbors=11)
neigh.fit(X_train_scaled,y_train)

y_test_pred=neigh.predict(X_test_scaled)
from sklearn.metrics import accuracy_score
accuracy_score(y_test,y_test_pred)