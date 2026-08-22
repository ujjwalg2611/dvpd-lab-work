import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("data/student_performance.csv")
print("Dataset Loaded Successfully!\n")

# Display first few rows
print("First 5 Rows of Dataset:")
print(df.head(), "\n")

print("Statistical Summary:\n")
print(df.describe(include='all'))


plt.figure(figsize=(8,5))
df['G3'].value_counts().sort_index().plot(kind='bar', color='skyblue')
plt.title("Bar Plot of Final Grades (G3)")
plt.xlabel("Grade")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8,5))
plt.hist(df['G3'], bins=10, color='orange', edgecolor='black')
plt.title("Histogram of Final Grades (G3)")
plt.xlabel("Grade")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8,5))
plt.scatter(df['G1'], df['G3'], alpha=0.7, color='green')
plt.title("Scatter Plot: G1 vs G3")
plt.xlabel("First Period Grade (G1)")
plt.ylabel("Final Grade (G3)")
plt.show()

print("""
Description of Plots:
- Bar Plot: Shows the frequency of students achieving each final grade (G3).
- Histogram: Displays the distribution of final grades among students.
- Scatter Plot: Reveals relationship between first period (G1) and final grade (G3).
""")


def pearson_corr(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sqrt(np.sum((x - x_mean)**2) * np.sum((y - y_mean)**2))
    return numerator / denominator

user_corr = pearson_corr(df['G1'], df['G3'])
print(f"User-defined Pearson Correlation (G1 vs G3): {user_corr:.4f}")

inbuilt_corr = df['G1'].corr(df['G3'])
print(f"In-built Pearson Correlation (G1 vs G3): {inbuilt_corr:.4f}")

if np.isclose(user_corr, inbuilt_corr, atol=1e-4):
    print("✅ The user-defined and in-built correlation values match!")
else:
    print("❌ The correlation values differ.")


plt.figure(figsize=(10,7))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap of Student Performance Dataset")
plt.show()
