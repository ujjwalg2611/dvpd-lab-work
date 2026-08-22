import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_excel("data/farmer_advisor_dataset.xlsx")

print("\n===== Step (a): Original Dataset Info =====")
print(df.info())
print("\nSample rows:")
print(df.head())

df_no_cat = df.drop(columns=["Crop_Type", "Farm_ID"])
X_no_cat = df_no_cat.drop(columns=["Sustainability_Score"])
y = df_no_cat["Sustainability_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X_no_cat, y, test_size=0.2, random_state=42
)

model_no_cat = LinearRegression()
model_no_cat.fit(X_train, y_train)
y_pred_no_cat = model_no_cat.predict(X_test)

r2_no_cat = r2_score(y_test, y_pred_no_cat)
mae_no_cat = mean_absolute_error(y_test, y_pred_no_cat)
rmse_no_cat = np.sqrt(mean_squared_error(y_test, y_pred_no_cat))

print("\n===== Step (b): Model WITHOUT Categorical Attribute =====")
print(f"R² Score: {r2_no_cat:.4f}")
print(f"MAE: {mae_no_cat:.4f}")
print(f"RMSE: {rmse_no_cat:.4f}")

df_encoded = df.drop(columns=["Farm_ID"])
X = df_encoded.drop(columns=["Sustainability_Score"])
y = df_encoded["Sustainability_Score"]

column_transformer = ColumnTransformer(
    transformers=[
        ("encoder", OneHotEncoder(drop="first"), ["Crop_Type"])
    ],
    remainder="passthrough"
)

X_encoded = column_transformer.fit_transform(X)

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

model_encoded = LinearRegression()
model_encoded.fit(X_train2, y_train2)
y_pred_encoded = model_encoded.predict(X_test2)

r2_encoded = r2_score(y_test2, y_pred_encoded)
mae_encoded = mean_absolute_error(y_test2, y_pred_encoded)
rmse_encoded = np.sqrt(mean_squared_error(y_test2, y_pred_encoded))

print("\n===== Step (d): Model WITH Encoded Categorical Attribute =====")
print(f"R² Score: {r2_encoded:.4f}")
print(f"MAE: {mae_encoded:.4f}")
print(f"RMSE: {rmse_encoded:.4f}")

comparison_table = pd.DataFrame({
    "Model": ["Without Categorical", "With Encoded Categorical"],
    "R² Score": [r2_no_cat, r2_encoded],
    "MAE": [mae_no_cat, mae_encoded],
    "RMSE": [rmse_no_cat, rmse_encoded]
})

print("\n===== Step (e): Model Comparison =====")
print(comparison_table)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

X_train3, X_test3, y_train3, y_test3 = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model_scaled = LinearRegression()
model_scaled.fit(X_train3, y_train3)
y_pred_scaled = model_scaled.predict(X_test3)

r2_scaled = r2_score(y_test3, y_pred_scaled)
mae_scaled = mean_absolute_error(y_test3, y_pred_scaled)
rmse_scaled = np.sqrt(mean_squared_error(y_test3, y_pred_scaled))

print("\n===== Step (f): After Z-Score Normalization =====")
print(f"R² Score: {r2_scaled:.4f}")
print(f"MAE: {mae_scaled:.4f}")
print(f"RMSE: {rmse_scaled:.4f}")

final_results = pd.DataFrame({
    "Model Version": [
        "Without Categorical Attribute",
        "With Encoded Categorical Attribute",
        "With Z-Score Normalization"
    ],
    "R² Score": [r2_no_cat, r2_encoded, r2_scaled],
    "MAE": [mae_no_cat, mae_encoded, mae_scaled],
    "RMSE": [rmse_no_cat, rmse_encoded, rmse_scaled]
})

print("\n===== FINAL COMPARISON TABLE =====")
print(final_results)

print("\n✅ Assignment completed successfully — all parts (a)–(f) fulfilled.")