import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Sample data: 2D points
X = np.array([
    [1, 2], [1.5, 1.8], [1, 0.6],
    [9, 11], [8, 9], [9.5, 10],
    [5, 5], [4.5, 4.8], [5.2, 5.1]
])

# Create and fit the model (K=3 clusters)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X)

# Get cluster assignments and centroids
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

print("Cluster labels:", labels)
print("Centroids:\n", centroids)

# Visualize
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=100)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.legend()
plt.title("K-Means Clustering")
plt.show()

import numpy as np

def kmeans_manual(X, k, max_iters=100):
    # Randomly pick k initial centroids from the data
    centroids = X[np.random.choice(len(X), k, replace=False)]
    
    for _ in range(max_iters):
        # Assign each point to nearest centroid
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        
        # Recompute centroids as mean of assigned points
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        # Stop if centroids don't change
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    
    return labels, centroids