import pandas as pd
import json
import urllib.request

print("Mengambil data historis cuaca (2020 - 2026)...")

# Endpoint API Open-Meteo untuk data harian (Suhu Rata-rata & Kelembaban) di area Baleendah
url = "https://archive-api.open-meteo.com/v1/archive?latitude=-6.994&longitude=107.628&start_date=2020-01-01&end_date=2026-03-31&daily=temperature_2m_mean,relative_humidity_2m_mean&timezone=Asia%2FJakarta"

try:
    # Meminta data dari server
    with urllib.request.urlopen(url) as response:
        data = json.loads(response.read().decode())

    # Memasukkan data ke dalam format tabel (DataFrame Pandas)
    df = pd.DataFrame({
        'Tanggal': data['daily']['time'],
        'Temperature': data['daily']['temperature_2m_mean'],
        'Humidity': data['daily']['relative_humidity_2m_mean']
    })

    # Membersihkan data yang kosong/gagal terekam
    df = df.dropna()

    # Menyimpan ke file CSV
    df.to_csv("cuaca.csv", index=False)
    print("Selesai! File 'cuaca.csv' berhasil dibuat.")
    print(f"Total data terkumpul: {len(df)} hari.")

except Exception as e:
    print("Terjadi kesalahan saat mengunduh data:", e)