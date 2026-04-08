import pandas as pd
path="/content/Crop_recommendation (1).csv"
df = pd.read_csv(path)
df.head()

df.isnull().sum()

df.duplicated().sum()

df = df.drop(columns=['Unnamed: 8', 'Unnamed: 9'])
df.head()
all_numeric = all(df.dtypes != 'object')
print(f"Is the dataset ready for AI? {all_numeric}")
df.head()

from sklearn.model_selection import train_test_split
x=df.drop(['label'],axis=1)
y=df['label']
print(x,y)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])

# Display the first few rows to show the encoded 'label' column
df.head()

all_numeric = all(df.dtypes != 'object')
print(f"Is the dataset ready for AI? {all_numeric}")

x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(x_train, y_train)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
y_pred = rf.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_rep)

