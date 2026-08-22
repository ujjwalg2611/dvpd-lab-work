import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/student_performance.csv")
target = df.columns[-1]

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
df_no_cat = df.drop(columns=categorical_cols)

y = df_no_cat[target]
X = df_no_cat.drop(columns=[target])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf1 = RandomForestRegressor(random_state=42)
rf1.fit(X_train, y_train)
pred1 = rf1.predict(X_test)
print("MODEL 1")
print(r2_score(y_test, pred1))
print(np.sqrt(mean_squared_error(y_test, pred1)))

df_encoded = df.copy()
le = LabelEncoder()
for col in categorical_cols:
    if df[col].nunique() <= 5:
        df_encoded[col] = le.fit_transform(df[col])
    else:
        df_encoded = pd.get_dummies(df_encoded, columns=[col], drop_first=True)

y2 = df_encoded[target]
X2 = df_encoded.drop(columns=[target])
X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y2, test_size=0.2, random_state=42)
rf2 = RandomForestRegressor(random_state=42)
rf2.fit(X_train2, y_train2)
pred2 = rf2.predict(X_test2)
print("MODEL 2")
print(r2_score(y_test2, pred2))
print(np.sqrt(mean_squared_error(y_test2, pred2)))

def my_spearman(x, y):
    xr = x.rank()
    yr = y.rank()
    d = xr - yr
    n = len(d)
    return 1 - (6 * sum(d*d)) / (n * (n*n - 1))

ud = {}
for col in df_no_cat.columns:
    if col != target:
        ud[col] = my_spearman(df_no_cat[col], df_no_cat[target])

print(pd.Series(ud))

inbuilt = df_no_cat.corr(method="spearman")[target]
print(inbuilt)

print(pd.Series(ud) - inbuilt.drop(target))

plt.figure(figsize=(12,6))
sns.heatmap(df_no_cat.corr(method='spearman'), annot=True, cmap="coolwarm")
plt.show()

selected = list(inbuilt[abs(inbuilt) > 0.15].index)
selected.remove(target)

X3 = df_no_cat[selected]
y3 = df_no_cat[target]
X_train3, X_test3, y_train3, y_test3 = train_test_split(X3, y3, test_size=0.2, random_state=42)
rf3 = RandomForestRegressor(random_state=42)
rf3.fit(X_train3, y_train3)
pred3 = rf3.predict(X_test3)

print("MODEL 3")
print(r2_score(y_test3, pred3))
print(np.sqrt(mean_squared_error(y_test3, pred3)))

print("FINAL COMPARISON")
print("M1 =", r2_score(y_test, pred1))
print("M2 =", r2_score(y_test2, pred2))
print("M3 =", r2_score(y_test3, pred3))
