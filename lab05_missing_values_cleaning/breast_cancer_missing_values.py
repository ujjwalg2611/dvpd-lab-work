# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/Breast_cancer_dataset.csv")

# (a) Find null values and fill them with the mean
df = df.fillna(df.mean(numeric_only=True))

# (b) Print the description of the dataset
print("\nDataset Description:\n", df.describe(include="all"))

# (c) Distribution of benign vs malignant cases
plt.figure(figsize=(6,4))
sns.countplot(x='diagnosis', data=df)
plt.title("Distribution of Benign vs Malignant Cases")
plt.show()

# (d) Histograms of all features
df.hist(figsize=(20,20), bins=30)
plt.tight_layout()
plt.show()

# (e) Statistical distribution differences (example: radius_mean, texture_mean, area_mean)
features = ['radius_mean', 'texture_mean', 'area_mean']
for f in features:
    plt.figure(figsize=(8,4))
    sns.histplot(data=df, x=f, hue='diagnosis', kde=True, element="step")
    plt.title(f"Distribution of {f} by Diagnosis")
    plt.show()

# (f) Show correlation of all features
plt.figure(figsize=(15,10))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap of Features")
plt.show()

# (g) Top 5 features most correlated with diagnosis
# Convert diagnosis column to binary (M=1, B=0)
df['diagnosis_binary'] = df['diagnosis'].map({'M':1, 'B':0})
correlations = df.corr(numeric_only=True)['diagnosis_binary'].drop('diagnosis_binary')
top5_features = correlations.abs().sort_values(ascending=False).head(5)

print("\nTop 5 Features related to Breast Cancer:\n", top5_features)
