import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=200, centers=4, random_state=42)
k_values = [1, 3, 5]
plt.figure(figsize=(14,4))
for i, k in enumerate(k_values):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_
    plt.subplot(1,3,i+1)
    plt.scatter(X[:,0], X[:,1], c=labels, cmap='viridis')
    plt.scatter(centers[:,0], centers[:,1], c='red', marker='X', s=200)
    plt.title(k)
plt.show()

