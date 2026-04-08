#exp1
import math
import numpy as np
from scipy import linalg
print(math.floor(5.8))
print(math.ceil(5.8))
print(math.sqrt(16))
print(math.isqrt(16))
print(math.gcd(2,3))

a=np.array([[1,5,6],[4,7,8]])
print(a.ndim)
print(a.shape)
print(a.size)
print(np.sort(a))
print(np.sin(a))
print(a.sum())
print(a.mean())
a=np.array([[1,2],[3,4]])
print(np.linalg.det(a))
n1,n2=np.linalg.eig(a)
print(n1,n2)

l=list(range(1,61))
a=np.array(l)
print(a.reshape(20,3))
print(a.reshape(5,4,3))

a=np.array([[1,2],[3,4]])
det1=linalg.det(a)
print(det1)
v,e=linalg.eig(a)
print(v,e)


#exp2
import pandas as pd
s=pd.Series([1,2,3,4,5])
print(s)

for i in range(len(s)):
  print("index",s.index[i],"values",s.values[i])


import numpy as np
import pandas as pd
a=pd.array([1,2,3,4,5])
s=pd.Series([2,3,3,4,5])
print(a==s)

import pandas as pd
a=[1,2,3,4,5]
i=["a","b","c","d","e"]
se=pd.Series(a,index=i)
print(se)

for i in range(len(se)):
  print(se.index[i]," ",se.values[i])

import pandas as pd
df=pd.read_csv("data.csv")
print(df.head(1))

import matplotlib.pyplot as plt
plt.plot([1,2],[2,3])
plt.xlabel("average")
plt.ylabel("value")
plt.title("graph")
plt.show()

#exp3
import pandas as pd
data={
    "name":["ram","riya"],
    "roll":[12,33]
}
df=pd.DataFrame(data)
print(df)

import pandas as pd
df=pd.read_csv("data.csv")
print(df.head(1))

import pandas as pd
data={"data":[1,2,3,4,5,6,7,8]}
df=pd.DataFrame(data)
mea=df["data"].mean()
mo=df["data"].mode()[0]
med=df["data"].median()
v=df["data"].var()
st=df["data"].std()
print(mea,med,mo,v,st)