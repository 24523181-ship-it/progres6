import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. LOAD DATA
print("Loading data...")
df = pd.read_csv('mmm.csv')  # Sesuaikan nama file CSV Anda

print(f"Dataset shape: {df.shape}")
print("\nColumn names:")
print(df.columns.tolist())
print("\nFirst few rows:")
print(df.head())

# 2. DATA CLEANING
print("\n=== DATA CLEANING ===")

# Hapus baris dengan missing values
df = df.dropna()

# Hapus duplikat
df = df.drop_duplicates()

print(f"Shape after cleaning: {df.shape}")

# 3. FEATURE ENGINEERING
print("\n=== FEATURE ENGINEERING ===")

# Identifikasi kolom kategorikal dan numerikal
# Sesuaikan dengan nama kolom di dataset Anda
categorical_cols = ['model', 'transmisi', 'bahan_bakar']
numerical_cols = ['tahun', 'jarak_tempuh', 'pajak', 'mpg', 'ukuran_mesin']

# Label Encoding untuk kolom kategorikal
label_encoders = {}
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"Encoded {col}: {len(le.classes_)} unique values")

# 4. PREPARE X dan y
print("\n=== PREPARING DATA FOR TRAINING ===")

# Features (X)
feature_cols = [col + '_encoded' for col in categorical_cols if col in df.columns]
feature_cols += [col for col in numerical_cols if col in df.columns]

X = df[feature_cols]
y = df['harga']  # Sesuaikan dengan nama kolom harga Anda

print(f"Features: {feature_cols}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# 5. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# 6. TRAINING MODEL
print("\n=== TRAINING MODEL ===")
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. EVALUATE
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"\nTraining R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")

# 8. SAVE MODEL dan ENCODERS
print("\n=== SAVING MODEL ===")

# Save model
with open('car_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

# Save feature columns
with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

# Save unique values untuk dropdown di Streamlit
unique_values = {}
for col in categorical_cols:
    if col in df.columns:
        unique_values[col] = sorted(df[col].unique().tolist())

with open('unique_values.pkl', 'wb') as f:
    pickle.dump(unique_values, f)

print("\n✅ Model saved successfully!")
print("Files created:")
print("- car_price_model.pkl")
print("- label_encoders.pkl")
print("- feature_columns.pkl")
print("- unique_values.pkl")

# 9. TEST PREDICTION
print("\n=== TESTING PREDICTION ===")
sample = X_test.iloc[0:1]
prediction = model.predict(sample)
actual = y_test.iloc[0]

print(f"Sample prediction: ${prediction[0]:,.0f}")
print(f"Actual price: ${actual:,.0f}")
print(f"Difference: ${abs(prediction[0] - actual):,.0f}")