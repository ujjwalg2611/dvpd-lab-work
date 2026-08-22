# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/StudentsPerformance.csv")

# 1. Total number of rows and columns
print("Shape of dataset:", df.shape)

# 2. Column names and data types
print("\nColumn Names and Data Types:\n", df.dtypes)

# 3. Missing values
print("\nMissing Values:\n", df.isnull().sum())

# 4. Fill missing values (mean for numerical, mode for categorical)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['int64', 'float64']:
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)

# 5. Check for duplicate rows
print("\nNumber of Duplicate Rows:", df.duplicated().sum())

# 6. Summary statistics
print("\nSummary Statistics:\n", df.describe())

# 7. Outliers detection (Boxplot)
for col in df.select_dtypes(include=np.number).columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Outliers in {col}")
    plt.show()

# 8. Boxplot for each column
for col in df.select_dtypes(include=np.number).columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(y=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

# 9. Scatter plots (example: Math Score vs Reading Score if present)
if 'math score' in df.columns and 'reading score' in df.columns:
    plt.figure(figsize=(7,5))
    sns.scatterplot(x='math score', y='reading score', data=df, hue='gender', alpha=0.7)
    plt.title("Math Score vs Reading Score")
    plt.show()

# 10. Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

# 11. Explore data by Gender
if 'gender' in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x='gender', y='math score', data=df)
    plt.title("Math Score by Gender")
    plt.show()

# 12. Explore data by Parents' Education
if "parental level of education" in df.columns:
    plt.figure(figsize=(10,6))
    sns.boxplot(x='parental level of education', y='math score', data=df)
    plt.xticks(rotation=45)
    plt.title("Math Score by Parents' Education")
    plt.show()
