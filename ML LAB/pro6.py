import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data={
    "Number":[1,2,3,4,5,6,7],
    "mul2":[2,4,6,8,10,12,14]
}

df=pd.DataFrame(data)
df.head()

plt.plot("Number","mul2",data=df)
plt.show()

x=df.iloc[:,:-1]
y=df["mul2"]

x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
lr=LinearRegression()
lr.fit(x_train,y_train)


y_pred=lr.predict(x_test)
print(y)

lr.predict([[3]])

predictions=pd.DataFrame({"actual":y_test,"pred":y_pred})

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_pred))