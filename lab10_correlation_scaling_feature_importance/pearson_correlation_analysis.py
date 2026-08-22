import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler


df = pd.read_excel("data/student_performance.xlsx")


num_df = df.select_dtypes(include='number')


pearson_corr = num_df.corr(method='pearson')
print("Pearson Correlation Matrix:\n")
print(pearson_corr)


plt.figure()
plt.imshow(pearson_corr)
plt.colorbar()
plt.xticks(range(len(pearson_corr.columns)), pearson_corr.columns, rotation=45)
plt.yticks(range(len(pearson_corr.columns)), pearson_corr.columns)
plt.title("Pearson Correlation Heatmap")
plt.tight_layout()
plt.show()


minmax_scaler = MinMaxScaler()
minmax_scaled = pd.DataFrame(
    minmax_scaler.fit_transform(num_df),
    columns=num_df.columns
)

print("\nMin-Max Scaled Data:\n")
print(minmax_scaled.head())


zscore_scaler = StandardScaler()
zscore_scaled = pd.DataFrame(
    zscore_scaler.fit_transform(num_df),
    columns=num_df.columns
)

print("\nZ-Score Scaled Data:\n")
print(zscore_scaled.head())


maxabs_scaler = MaxAbsScaler()
maxabs_scaled = pd.DataFrame(
    maxabs_scaler.fit_transform(num_df),
    columns=num_df.columns
)

print("\nMaxAbs Scaled Data:\n")
print(maxabs_scaled.head())


importance = pearson_corr.abs().mean().sort_values(ascending=False)
print("\nFeature Importance (Mean Absolute Correlation):\n")
print(importance)