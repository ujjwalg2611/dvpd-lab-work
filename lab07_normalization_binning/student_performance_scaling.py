import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler

file_path = "data/student_performance.csv"
df = pd.read_csv(file_path)

print("Dataset Loaded Successfully")
print("Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

num_df = df.select_dtypes(include=[np.number])

minmax_scaler = MinMaxScaler()
minmax_scaled = pd.DataFrame(minmax_scaler.fit_transform(num_df), columns=num_df.columns)

zscore_scaler = StandardScaler()
zscore_scaled = pd.DataFrame(zscore_scaler.fit_transform(num_df), columns=num_df.columns)

maxabs_scaler = MaxAbsScaler()
maxabs_scaled = pd.DataFrame(maxabs_scaler.fit_transform(num_df), columns=num_df.columns)

plt.figure(figsize=(18, 10))
for i, column in enumerate(num_df.columns[:4]):
    plt.subplot(4, 4, i + 1)
    plt.hist(num_df[column], bins=20, color='skyblue', alpha=0.7)
    plt.title(f"Original - {column}")
    plt.subplot(4, 4, i + 5)
    plt.hist(minmax_scaled[column], bins=20, color='orange', alpha=0.7)
    plt.title(f"Min-Max - {column}")
    plt.subplot(4, 4, i + 9)
    plt.hist(zscore_scaled[column], bins=20, color='green', alpha=0.7)
    plt.title(f"Z-Score - {column}")
    plt.subplot(4, 4, i + 13)
    plt.hist(maxabs_scaled[column], bins=20, color='red', alpha=0.7)
    plt.title(f"Max-Abs - {column}")
plt.tight_layout()
plt.suptitle("Histogram Comparison of Normalization Techniques", fontsize=16, y=1.02)
plt.show()

corr = num_df.corr(method='pearson')
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Pearson Correlation Heatmap of Features", fontsize=16)
plt.show()

if 'FinalGrade' in num_df.columns:
    feature_corr = corr['FinalGrade'].sort_values(ascending=False)
    print("\nFeature Correlation with FinalGrade:\n")
    print(feature_corr)
    plt.figure(figsize=(10, 5))
    feature_corr.drop('FinalGrade').plot(kind='bar', color='steelblue')
    plt.title("Correlation of Features with FinalGrade", fontsize=14)
    plt.ylabel("Correlation Coefficient")
    plt.show()

print("\nANALYSIS SUMMARY")
print("1. Min-Max Scaling → Best for bounded models (e.g., Neural Networks).")
print("2. Z-Score Normalization → Best for Gaussian data or distance-based models.")
print("3. Max-Abs Scaling → Best for sparse datasets.")
print("\nFeatures highly correlated with FinalGrade (|r| > 0.7) are most influential.")
