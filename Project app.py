import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.title("World Development Measurement Analysis")

file_path = "World_development_mesurement.xlsx"
df = pd.read_excel(file_path, sheet_name="world_development")

st.header("Data Overview")
st.write(df.head())
st.write(df.tail())
st.write(f"Data shape: {df.shape}")
st.write("Column names:", df.columns.tolist())
st.write("Data types:")
st.write(df.dtypes)
st.write("Missing values count:")
st.write(df.isnull().sum())

# Data Cleaning
currency_cols = ["GDP", "Health Exp/Capita", "Tourism Inbound", "Tourism Outbound", "Business Tax Rate"]
for col in currency_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(r"[\$,]", "", regex=True)
        df[col] = pd.to_numeric(df[col], errors="coerce")

st.header("Missing Values Heatmap")
fig, ax = plt.subplots(figsize=(12,6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=ax)
plt.title("Missing Values Heatmap")
st.pyplot(fig)

st.header("Distribution of Numerical Features")
numeric_cols = df.select_dtypes(include=[np.number]).columns
fig, ax = plt.subplots(figsize=(18,18))
df[numeric_cols].hist(bins=30, color="skyblue", edgecolor="black", ax=ax)
plt.suptitle("Distribution of Numerical Features")
st.pyplot(fig)

st.header("Correlation Heatmap of Numerical Features")
fig, ax = plt.subplots(figsize=(14,10))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
plt.title("Correlation Heatmap of Numerical Features")
st.pyplot(fig)

st.header("Pairplot of First 5 Numeric Columns")
sample_df = df.sample(200, random_state=42)
fig = sns.pairplot(sample_df[numeric_cols[:5]])
st.pyplot(fig)

st.header("Top 10 Countries by Average GDP")
country_stats = df.groupby("Country")[["GDP", "CO2 Emissions", "Population Total"]].mean().sort_values("GDP", ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10,6))
sns.barplot(x=country_stats.index, y=country_stats["GDP"], ax=ax)
plt.xticks(rotation=75)
plt.title("Top 10 Countries by Average GDP")
st.pyplot(fig)

st.header("Clustering Analysis")
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X = df.select_dtypes(include=[np.number]).fillna(0)
st.write("Shape of numeric dataset:", X.shape)

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertia = []
silhouette_scores = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

fig, ax = plt.subplots(figsize=(10,5))
ax.plot(K, inertia, marker="o")
ax.set_title("Elbow Method (Inertia vs K)")
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Inertia")
st.pyplot(fig)

fig, ax = plt.subplots(figsize=(10,5))
ax.plot(K, silhouette_scores, marker="s", color="red")
ax.set_title("Silhouette Score vs K")
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Silhouette Score")
st.pyplot(fig)

# Apply KMeans with Optimal K (example: k=4)
optimal_k = 4   # <-- Adjust based on elbow & silhouette plot
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataframe
df["Cluster"] = clusters

# PCA for Visualization (2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(10,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df["Cluster"], palette="Set1", s=50, ax=ax)
plt.title("Countries Clustered (PCA 2D Projection)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Cluster")
st.pyplot(fig)

st.header("Cluster Summary")
cluster_summary = df.groupby("Cluster").mean(numeric_only=True)
st.write(cluster_summary)

for c in df["Cluster"].unique():
    st.write(f"Cluster {c} Countries:")
    st.write(df[df["Cluster"] == c]["Country"].head(10).tolist())

st.header("Model Building")
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Clean currency/object columns
currency_cols = ["GDP", "Health Exp/Capita", "Tourism Inbound", "Tourism Outbound", "Business Tax Rate"]
for col in currency_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(r"[\$,]", "", regex=True)
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop non-numeric + categorical (for regression, keep numeric only)
X = df.drop(columns=["Country", "GDP"], errors="ignore")   # features
X = X.select_dtypes(include=[np.number]).fillna(0)

y = df["GDP"].fillna(0)  # Target variable: GDP

st.write("Feature shape:", X.shape)
st.write("Target shape:", y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

# Training and Evaluation
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {"RMSE": rmse, "R2 Score": r2}

results_df = pd.DataFrame(results).T
st.write("Model Performance:")
st.write(results_df)

# Cross Validation (Example)
cv_scores = cross_val_score(LinearRegression(), X_train_scaled, y_train, cv=5, scoring="r2")
st.write("Cross-validation R2 scores (Linear Regression):", cv_scores)
st.write("Average R2:", cv_scores.mean())

# Feature Importance (Random Forest)
rf = models["Random Forest"]
importances = rf.feature_importances_
feat_imp = pd.DataFrame({"Feature": X.columns, "Importance": importances})
feat_imp = feat_imp.sort_values("Importance", ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10,6))
sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="viridis", ax=ax)
plt.title("Top 10 Important Features (Random Forest)")
st.pyplot(fig)



