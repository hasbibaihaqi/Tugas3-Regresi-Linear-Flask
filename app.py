from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# --- VERSI LOKAL LAPTOP: Cukup panggil nama filenya saja ---
df_train = pd.read_csv('cuaca.csv')
X_train = df_train[['Humidity']]
Y_train = df_train['Temperature']

model = LinearRegression()
model.fit(X_train, Y_train)
# -----------------------------------------------------------

@app.route('/', methods=['GET', 'POST'])
def index():
    prediksi_suhu = None
    input_humidity = None
    plot_url = None

    if request.method == 'POST':
        try:
            # 1. Menerima Input Manual
            input_humidity = float(request.form['humidity'])
            
            # 2. Pemrosesan Data dan Perhitungan Regresi
            data_input = pd.DataFrame({'Humidity': [input_humidity]})
            hasil = model.predict(data_input)
            prediksi_suhu = round(hasil[0], 2)

            # 3. Membuat Visualisasi Grafik Sesuai Modul
            # VERSI LOKAL LAPTOP: Cukup panggil nama filenya saja
            df = pd.read_csv('cuaca.csv')
            
            plt.figure(figsize=(8, 5))
            
            plt.scatter(df['Humidity'], df['Temperature'], color='blue', s=20, label="Data Aktual", zorder=1)
            
            x_min = df['Humidity'].min()
            x_max = df['Humidity'].max()
            X_garis_df = pd.DataFrame({'Humidity': [x_min, x_max]}) 
            Y_garis = model.predict(X_garis_df)
            
            plt.plot([x_min, x_max], Y_garis, color='red', linewidth=2, label="Prediksi (Regresi Linear)", zorder=2)
            
            plt.scatter([input_humidity], [prediksi_suhu], color='black', s=200, marker='*', zorder=3, label="Titik Tebakan Anda")
            
            plt.xlabel("Kelembaban Udara")
            plt.ylabel("Suhu (°C)")
            plt.title("Hasil Prediksi Regresi Linear")
            plt.legend()

            img = io.BytesIO()
            plt.savefig(img, format='png', bbox_inches='tight')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode('utf8')
            plt.close()

        except ValueError:
            prediksi_suhu = "Error: Input harus berupa angka."

    return render_template('index.html', prediksi=prediksi_suhu, kelembaban=input_humidity, plot_url=plot_url)

if __name__ == '__main__':
    app.run(debug=True)
