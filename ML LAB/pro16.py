import pandas as pd
import numpy as np
from collections import Counter

def entropy(y):
 counts=np.bincount(y)
 probabilities=counts/len(y)
 return -np.sum([p*np.log2(p) for p in probabilities if p>0])

def information_gain(x,y,feature_index):
  parent_entropy=entropy(y)
  values,counts=np.unique(x[:,feature_index],return_counts=True)
  weighted_entropy=sum((counts[i]/len(y))*entropy(y[x[:,feature_index]==values[i]])
  for i in range(len(values))
  )
  return parent_entropy-weighted_entropy


class ID3tree:
  def __init__(self,max_depth=None):
    self.max_depth=max_depth
    self.tree=None

  def fit(self, X, y, available_features_indices, depth=0):
    if len(set(y))==1:

      return y[0]
    if not available_features_indices or (self.max_depth and depth >= self.max_depth ):
      return Counter(y).most_common(1)[0][0]
    gains = [information_gain(X, y, i) for i in available_features_indices]
    if all(g <= 0 for g in gains):
        return Counter(y).most_common(1)[0][0]
    best_feature_relative_idx = np.argmax(gains)
    best_feature_original_idx = available_features_indices[best_feature_relative_idx]
    tree = {best_feature_original_idx: {}}
    unique_values = np.unique(X[:, best_feature_original_idx])


    for value in unique_values:

      mask = (X[:, best_feature_original_idx] == value)
      subset_y = y[mask]
      subset_X = X[mask]
      new_available_features_indices = [idx for idx in available_features_indices if idx != best_feature_original_idx]
      tree[best_feature_original_idx][value] = self.fit(subset_X, subset_y, new_available_features_indices, depth + 1)

    return tree

  def train(self, X, y):

    self.tree = self.fit(X, y, list(range(X.shape[1])))

  def predict_single(self, x, tree):
    if not isinstance(tree, dict):
      return tree
    feature_original_idx = next(iter(tree))
    feature_value = x[feature_original_idx]


    if feature_value not in tree[feature_original_idx]:
        return 0

    return self.predict_single(x, tree[feature_original_idx][feature_value])

  def predict(self, X):
    return np.array([self.predict_single(x, self.tree) for x in X ])
  
data=np.array([
['Sunny', 'Hot', 'High', 'No'],
    ['Sunny', 'Hot', 'High', 'Yes'],
    ['Overcast', 'Hot', 'High', 'Yes'],
    ['Rainy', 'Mild', 'High', 'Yes'],
    ['Rainy', 'Cool', 'Normal', 'No'],
])
x=data[:,:-1]
y=np.array([1 if label=='Yes' else 0 for label in data[:,-1]])

model = ID3tree()
model.train(x,y)
print(model.tree)