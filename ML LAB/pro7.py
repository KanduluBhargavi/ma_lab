import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

iris = datasets.load_iris()

# --- YOUR ORIGINAL CODE ---
X = iris.data[:, 0:1]
y = iris.data[:, 2]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)
y_pred = regr.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(X_test[:, 0], y_test, color='black', label='Actual Data')
plt.plot(X_test[:, 0], y_pred, color='blue', linewidth=3, label='Regression Line')
plt.title('Simple Linear Regression: Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# --- ADDED CONFUSION MATRIX SECTION ---
# Note: Confusion matrices require classification (predicting the 'target' species)
X_clf = iris.data  # Using all features for better accuracy
y_clf = iris.target # The species labels (0, 1, 2)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# Using Logistic Regression for classification
clf = linear_model.LogisticRegression(max_iter=200)
clf.fit(X_train_c, y_train_c)
y_pred_c = clf.predict(X_test_c)

# Generate and plot the Confusion Matrix
cm = confusion_matrix(y_test_c, y_pred_c)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)

fig, ax = plt.subplots(figsize=(7, 5))
disp.plot(ax=ax, cmap=plt.cm.Blues)
plt.title('Confusion Matrix: Iris Species Classification')
plt.show()