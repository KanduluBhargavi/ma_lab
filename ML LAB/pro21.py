from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

olivetti_faces = fetch_olivetti_faces()

x=olivetti_faces.data
y=olivetti_faces.target

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=2)
gnb=GaussianNB()
gnb.fit(x_train,y_train)
print(gnb.score(x_test,y_test),gnb.score(x_train,y_train))

gnb.predict(x_test)