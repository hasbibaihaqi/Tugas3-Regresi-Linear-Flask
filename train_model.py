import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# 1. Load Dataset 
df = pd.read_csv('cuaca.csv')

# 2. Menentukan Variabel X (Independen) dan Y (Dependen)
X = df[['Humidity']]
Y = df['Temperature']

# 3. Split Data (80% untuk training, 20% untuk testing)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# 4. Train Model Regresi Linear
model = LinearRegression()
model.fit(X_train, Y_train)

# 5. Evaluasi Tingkat Keakuratan (Testing)
Y_pred = model.predict(X_test)
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("=== HASIL EVALUASI MODEL ===")
print(f"Rata-rata Margin Error (MAE) : Meleset sekitar {mae:.2f} °C")
print(f"Tingkat Akurasi (R-Squared)  : {(r2 * 100):.2f} %")
print("============================")

# 6. Simpan Model
with open('model_suhu.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model berhasil dilatih ulang dan disimpan!")