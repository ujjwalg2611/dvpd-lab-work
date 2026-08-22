# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/fifa_eda.csv")

# (a) Find null values and fill them with the median
df = df.fillna(df.median(numeric_only=True))

# (b) Find duplicate rows
duplicates = df[df.duplicated()]

# (c) Count the total number of data types
dtype_count = df.dtypes.value_counts()

# (d) How many unique nations are in the dataset?
unique_nations = df['Nationality'].nunique()

# (e) How many unique clubs are in the dataset?
unique_clubs = df['Club'].nunique()

# (f) Draw histogram for each feature
df.hist(figsize=(20,20), bins=30)
plt.tight_layout()
plt.show()

# (g) Bar plot of player count by position
plt.figure(figsize=(12,6))
sns.countplot(y='Position', data=df, order=df['Position'].value_counts().index)
plt.title("Player Count by Position")
plt.show()

# (h) Examine relationships between numerical features (correlation heatmap)
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap='coolwarm')
plt.title("Correlation Heatmap of Numerical Features")
plt.show()

# (i) Visualize players with highest release clauses
top_release = df.nlargest(10, 'Release Clause')
plt.figure(figsize=(12,6))
sns.barplot(x='Release Clause', y='Name', data=top_release)
plt.title("Top 10 Players by Release Clause")
plt.show()

# (j) Visualize distribution of player heights
plt.figure(figsize=(10,5))
sns.histplot(df['Height'], bins=30, kde=True)
plt.title("Distribution of Player Heights")
plt.show()

# (k) Identify players with tallest heights
tallest_players = df.nlargest(10, 'Height')[['Name','Height']]

# (l) Top 10 players by overall rating
top_overall = df.nlargest(10, 'Overall')[['Name','Overall']]

# (m) Relationship between potential and value
plt.figure(figsize=(10,5))
sns.scatterplot(x='Potential', y='Value', data=df)
plt.title("Potential vs Value")
plt.show()

# (n) Average weight by position
avg_weight_by_pos = df.groupby('Position')['Weight'].mean()

# ------------------- Print Results -------------------
print("\nDuplicate Rows:\n", duplicates.head())
print("\nData Type Count:\n", dtype_count)
print("\nUnique Nations:", unique_nations)
print("\nUnique Clubs:", unique_clubs)
print("\nTallest Players:\n", tallest_players)
print("\nTop 10 Players by Overall Rating:\n", top_overall)
print("\nAverage Weight by Position:\n", avg_weight_by_pos)
