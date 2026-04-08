import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt



breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


dtree_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)


dtree_classifier.fit(X_train, y_train)

y_pred = dtree_classifier.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

plt.figure(figsize=(20, 15))
plot_tree(dtree_classifier,
          feature_names=breast_cancer.feature_names,
          class_names=breast_cancer.target_names,
          filled=True,
          rounded=True,
          proportion=True,
          fontsize=8)
plt.title('Decision Tree')
plt.show()