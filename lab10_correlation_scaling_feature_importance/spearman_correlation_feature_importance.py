import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler

df = pd.read_excel("data/student_performance.xlsx")
num_df = df.select_dtypes(include="number")

spearman_corr = num_df.corr(method="spearman")

plt.figure(figsize=(10,8))
sns.heatmap(spearman_corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()

target = num_df.columns[-1]
feature_importance = spearman_corr[target].abs().sort_values(ascending=False)
print(feature_importance)

minmax_scaled = pd.DataFrame(MinMaxScaler().fit_transform(num_df), columns=num_df.columns)
zscore_scaled = pd.DataFrame(StandardScaler().fit_transform(num_df), columns=num_df.columns)
maxabs_scaled = pd.DataFrame(MaxAbsScaler().fit_transform(num_df), columns=num_df.columns)

print(minmax_scaled.head())
print(zscore_scaled.head())
print(maxabs_scaled.head())