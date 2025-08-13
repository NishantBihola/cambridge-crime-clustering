# Cambridge Crime Clustering Project
# Author: Nishant BIhola


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# 1. Load Data
df = pd.read_csv("data/cambridge_crime_data.csv")

# 2. Basic Preprocessing
df.dropna(inplace=True)  # drop missing values

# Encode categorical columns if any
le_crime = LabelEncoder()
df['Crime type'] = le_crime.fit_transform(df['Crime type'])
le_neigh = LabelEncoder()
df['Neighborhood'] = le_neigh.fit_transform(df['Neighborhood'])

# Select features for clustering
X = df[['Crime type', 'Neighborhood']].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. K-Means Clustering
inertia_values = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(6,4))
plt.plot(k_range, inertia_values, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for K-Means')
plt.savefig("plots/elbow_curve.png")
plt.show()

# Optimal k (from elbow, adjust after visual inspection)
best_k = 4
kmeans = KMeans(n_clusters=best_k, random_state=42)
kmeans_clusters = kmeans.fit_predict(X_scaled)

print(f"K-Means Predicted clusters for first 10 samples: {kmeans_clusters[:10]}")

# Visualize K-Means clusters
plt.figure(figsize=(6,4))
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=kmeans_clusters, cmap='rainbow', s=10)
plt.xlabel('Crime Type')
plt.ylabel('Neighborhood')
plt.title('K-Means Clustering')
plt.savefig("plots/kmeans_clusters.png")
plt.show()

# 4. Hierarchical Clustering
linked = linkage(X_scaled, method='ward')

# Plot Dendrogram
plt.figure(figsize=(10, 5))
dendrogram(linked, truncate_mode='level', p=5)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample index')
plt.ylabel('Distance')
plt.savefig("plots/dendrogram.png")
plt.show()

# Fit Agglomerative Clustering
hier_clusters = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
hier_labels = hier_clusters.fit_predict(X_scaled)

print(f"Hierarchical Predicted clusters for first 10 samples: {hier_labels[:10]}")

# Visualize Hierarchical Clusters
plt.figure(figsize=(6,4))
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=hier_labels, cmap='rainbow', s=10)
plt.xlabel('Crime Type')
plt.ylabel('Neighborhood')
plt.title('Hierarchical Clustering')
plt.savefig("plots/hierarchical_clusters.png")
plt.show()
