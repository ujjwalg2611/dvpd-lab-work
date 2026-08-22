# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/Coffee_Chain_Sales.csv")

# 1. Total number of rows and columns
print("Shape of dataset:", df.shape)

# 2. Names and data types of each column
print("\nColumn Names and Data Types:\n", df.dtypes)

# 3. Missing values in each column
print("\nMissing Values:\n", df.isnull().sum())

# 4. Check for duplicate rows
print("\nNumber of Duplicate Rows:", df.duplicated().sum())

# 5. Summary statistics of numerical features
print("\nSummary Statistics:\n", df.describe())

# 6. Distribution of each numerical column
import scipy.stats as stats
for col in df.select_dtypes(include=np.number).columns:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    plt.show()
    skewness = df[col].skew()
    print(f"{col} skewness: {skewness:.2f}")

# 7. Bar graph of a categorical column (example: 'Product')
if 'Product' in df.columns:
    plt.figure(figsize=(8,5))
    df['Product'].value_counts().plot(kind='bar')
    plt.title("Bar Graph of Product")
    plt.xlabel("Product")
    plt.ylabel("Count")
    plt.show()

# 8. Outliers detection using boxplot
for col in df.select_dtypes(include=np.number).columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Outliers in {col}")
    plt.show()

# 9. Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes(include=['number']).corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

# 10. Scatter plot analysis (example: Sales vs Profit if available)
if 'Sales' in df.columns and 'Profit' in df.columns:
    plt.figure(figsize=(8,6))
    sns.scatterplot(x='Sales', y='Profit', data=df, hue='Product', alpha=0.7)
    plt.title("Scatter Plot: Sales vs Profit")
    plt.show()
