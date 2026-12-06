# 🎬 Netflix TV Shows Clustering (Unsupervised Machine Learning)

## 📌 Project Overview
This project analyzes Netflix TV Shows data to segment shows into meaningful groups using **K-Means Clustering** and **Hierarchical Clustering**. By examining release years, number of seasons, and production countries, this model helps streaming platforms understand content patterns and improve show recommendations.

---

## 🛠️ Methodology & Workflow
1. **Data Filtering & Feature Engineering:** Filtered the catalog specifically for `TV Show` entries and extracted numerical features (`release_year`, `seasons`, and `num_countries`), followed by `StandardScaler` normalization.
2. **Optimal K Selection (Elbow Method & Silhouette Score):** Tested cluster values ($K = 2$ to $7$) and selected **$K = 4$** based on the Elbow curve inflection point and Silhouette score balance.
3. **Model Comparison:** Built both **K-Means ($K=4$)** and **Agglomerative Hierarchical Clustering (Ward linkage)** models and cross-tabulated their cluster assignments.

---

## 📊 Visual Results

### 1. Elbow Method & Silhouette Score
![Elbow Method](1_elbow_method.png)

### 2. Hierarchical Clustering Dendrogram
![Dendrogram](2_dendrogram.png)

### 3. Netflix TV Shows Clusters ($K=4$)
![Clusters](3_clusters.png)

---

## 💡 Key Takeaways & Recommendation Logic
- **4 Distinct Show Segments:** Separates modern single-season releases, long-running multi-season hit series, older catalog shows, and international multi-country productions.
- **Model Consistency:** Both K-Means and Hierarchical clustering consistently isolate multi-season and multi-country series, confirming natural groupings in the dataset.
- **Content Recommendation:** Viewers finishing a series can be recommended other TV shows from the same cluster to match their preferred season length and regional style.
