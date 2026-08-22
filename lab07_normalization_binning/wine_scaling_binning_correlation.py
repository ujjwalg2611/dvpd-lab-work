import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler

file_path = "data/wine_clean.csv"
df = pd.read_csv(file_path)

print("Dataset Loaded Successfully")
print("Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

num_df = df.select_dtypes(include=[np.number])

minmax_scaler = MinMaxScaler()
zscore_scaler = StandardScaler()
maxabs_scaler = MaxAbsScaler()

minmax_scaled = pd.DataFrame(minmax_scaler.fit_transform(num_df), columns=num_df.columns)
zscore_scaled = pd.DataFrame(zscore_scaler.fit_transform(num_df), columns=num_df.columns)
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
plt.suptitle("Normalization Techniques Comparison", fontsize=16, y=1.02)
plt.show()

bins_list = [10, 15, 20]
for bins in bins_list:
    binned = pd.cut(num_df[num_df.columns[0]], bins=bins)
    plt.figure(figsize=(6, 4))
    plt.hist(num_df[num_df.columns[0]], bins=20, color='skyblue', alpha=0.7, label='Before Binning')
    plt.hist(pd.Series(binned).cat.codes, bins=bins, color='orange', alpha=0.7, label=f'After Binning ({bins} bins)')
    plt.title(f"Equal-Width Binning ({bins} bins) - {num_df.columns[0]}")
    plt.legend()
    plt.show()

num_bins = 3
quantile_bins = pd.qcut(num_df[num_df.columns[0]], q=num_bins, duplicates='drop')
plt.figure(figsize=(6, 4))
plt.hist(num_df[num_df.columns[0]], bins=20, color='skyblue', alpha=0.7, label='Before Binning')
plt.hist(pd.Series(quantile_bins).cat.codes, bins=num_bins, color='green', alpha=0.7, label=f'Equal-Frequency ({num_bins} bins)')
plt.title(f"Equal-Frequency Binning - {num_df.columns[0]}")
plt.legend()
plt.show()

corr = num_df.corr(method='pearson')
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Pearson Correlation Heatmap (Wine Dataset)", fontsize=16)
plt.show()

print("\nANALYSIS SUMMARY")
print("1. Min-Max Scaling → Best for algorithms sensitive to scale (e.g., Neural Networks).")
print("2. Z-Score Normalization → Centers data around 0, useful for normally distributed data.")
print("3. Max-Abs Scaling → Suitable for sparse data, preserves zero entries.")
print("\nEqual-Width Binning → Divides data range into equal intervals (good for uniform data).")
print("Equal-Frequency Binning → Ensures equal number of samples per bin (better for skewed data).")
print("\nAccording to analysis, Equal-Frequency Binning is generally better for skewed datasets as it maintains data distribution balance.")
