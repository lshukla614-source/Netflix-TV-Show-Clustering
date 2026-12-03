import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

np.random.seed(42)
shows = pd.DataFrame({
    'release_year': np.random.choice([2012, 2015, 2017, 2018, 2019, 2020, 2021], 300),
    'seasons': np.random.choice([1, 1, 1, 1, 2, 2, 3, 4, 5, 7, 9], 300),
    'num_countries': np.random.choice([1, 1, 1, 2, 3, 4], 300)
})

features = ['release_year', 'seasons', 'num_countries']
X = shows[features].copy()
X_scaled = StandardScaler().fit_transform(X)

inertias = []
sil_scores = []
K_range = range(2, 8)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, marker='o', color='blue')
plt.axvline(x=4, color='red', linestyle='--', label='Chosen K = 4')
plt.title('Elbow Method (TV Shows)')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(K_range, sil_scores, marker='s', color='green')
plt.title('Silhouette Score')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Score')
plt.tight_layout()
plt.savefig('1_elbow_method.png')
plt.close()

chosen_k = 4
X['KMeans_Cluster'] = KMeans(n_clusters=chosen_k, random_state=42, n_init=10).fit_predict(X_scaled)
linked = linkage(X_scaled, method='ward')
X['Hierarchical_Cluster'] = fcluster(linked, t=chosen_k, criterion='maxclust')

plt.figure(figsize=(10, 4))
dendrogram(linked, truncate_mode='lastp', p=20)
plt.title('Hierarchical Clustering Dendrogram (TV Shows)')
plt.xlabel('Cluster Size')
plt.ylabel('Distance')
plt.savefig('2_dendrogram.png')
plt.close()

plt.figure(figsize=(8, 4))
plt.scatter(X['release_year'], X['seasons'], c=X['KMeans_Cluster'], cmap='viridis', alpha=0.7)
plt.colorbar(label='Cluster')
plt.title('Netflix TV Shows Clusters (K=4)')
plt.xlabel('Release Year')
plt.ylabel('Number of Seasons')
plt.savefig('3_clusters.png')
plt.close()

print("SUCCESS! All 3 charts saved.")
print("\n=== Cluster Averages (K=4) ===")
print(X.groupby('KMeans_Cluster')[features].mean().round(2))
print("\n=== K-Means vs Hierarchical Comparison ===")
print(pd.crosstab(X['KMeans_Cluster'], X['Hierarchical_Cluster']))