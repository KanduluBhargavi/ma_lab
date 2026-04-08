import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
dataset = pd.DataFrame(data=iris.data, columns=iris.feature_names)
dataset['target'] = iris.target

print(dataset.head())

dataset.isnull().sum()

x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=10,test_size=0.2)
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train,y_train)

knn.score(x_test,y_test)
knn.score(x_train,y_train)
knn.predict(x_test)
print(y_test.to_numpy())



