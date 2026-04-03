from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Mencegah error tampilan GUI pada server backend
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load model yang sudah ditraining
with open('model_suhu.pkl', 'rb') as file:
    model = pickle.load(file)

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
            data_input = np.array([[input_humidity]])
            hasil = model.predict(data_input)
            prediksi_suhu = round(hasil[0], 2)

            # 3. Membuat Visualisasi Grafik Sesuai Modul
            df = pd.read_csv('cuaca.csv')
            
            plt.figure(figsize=(8, 5))
            
            # Sesuai modul: Plot Data Aktual menggunakan titik Biru
            plt.scatter(df['Humidity'], df['Temperature'], color='blue', s=20, label="Data Aktual", zorder=1)
            
            # Sesuai modul: Membuat Garis Regresi berwarna Merah
            # Mengambil nilai min & max agar garis lurus sempurna dan tidak berantakan
            x_min = df['Humidity'].min()
            x_max = df['Humidity'].max()
            X_garis = np.array([[x_min], [x_max]])
            Y_garis = model.predict(X_garis)
            plt.plot(X_garis, Y_garis, color='red', linewidth=2, label="Prediksi (Regresi Linear)", zorder=2)
            
            # Tambahan: Menandai hasil inputan dengan Bintang Hitam agar mudah dilihat dosen
            plt.scatter([input_humidity], [prediksi_suhu], color='black', s=200, marker='*', zorder=3, label="Titik Tebakan Anda")
            
            plt.xlabel("Kelembaban Udara")
            plt.ylabel("Suhu (°C)")
            plt.title("Hasil Prediksi Regresi Linear")
            plt.legend()

            # Mengubah grafik menjadi format gambar agar bisa dibaca oleh HTML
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