import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Sample dataset
data = {
    'Age': [20, 22, 25, 30, 35, 40, 45, 50, 55, 60],
    'Workout_Freq': [3, 4, 3, 2, 2, 1, 1, 2, 1, 1],
    'Calorie_Burn': [300, 350, 400, 250, 200, 150, 100, 180, 120, 110]
}

df = pd.DataFrame(data)

# Elbow Method to find optimal clusters
inertia = []
for k in range(1, 6):
    model = KMeans(n_clusters=k, random_state=0)
    model.fit(df)
    inertia.append(model.inertia_)

plt.plot(range(1, 6), inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()

# From elbow, assume 3 clusters
kmeans = KMeans(n_clusters=3, random_state=0)
df['Cluster'] = kmeans.fit_predict(df)

print(df)

# Visualize clusters
plt.scatter(df['Age'], df['Calorie_Burn'], c=df['Cluster'], cmap='rainbow')
plt.xlabel('Age')
plt.ylabel('Calorie Burn')
plt.title('K-Means Clustering of Fitness Members')
plt.show()
