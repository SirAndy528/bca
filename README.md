# BBCA AI Swing Analyst — Versi 2.1

Dashboard edukasi untuk swing trading BBCA 1–4 minggu. Tidak mengirim order ke broker dan tidak menjamin profit.

## Sinyal BUY / WAIT / SELL
- **BUY**: minimal 4 dari 5 konfirmasi teknikal terpenuhi, RSI di bawah 70.
- **SELL**: harga penutupan di bawah EMA50 dan MACD di bawah garis signal.
- **WAIT**: kondisi BUY atau SELL belum terkonfirmasi.
- Indikator: EMA20, EMA50, RSI14, MACD, volume dibanding MA20.
- Sinyal memakai candle harian terakhir yang tersedia. Periksa tanggal data dan konfirmasi di broker.

## Pemeriksaan otomatis harian (GitHub Actions)
Folder `.github/workflows/daily-bbca.yml` menjalankan `daily_signal.py` setiap hari kerja sekitar 17:30 WIB (jadwal cron UTC; waktu eksekusi GitHub dapat bergeser). Tidak perlu PC atau Streamlit tetap menyala.

1. Buat repository GitHub baru dan upload seluruh isi folder proyek ini, termasuk folder `.github`.
2. Di GitHub, buka tab **Actions** dan aktifkan workflow bila diminta.
3. Workflow akan berjalan pada hari kerja dan juga dapat dijalankan manual melalui **Actions → BBCA Daily Signal → Run workflow**.
4. Buka hasil run terbaru, bagian **Artifacts**, unduh `bbca-daily-signal` untuk melihat `daily_signal.json`.

Catatan penting: workflow ini menghasilkan file sinyal di GitHub Actions; belum mengirim notifikasi Telegram/email/WhatsApp. Notifikasi memerlukan konfigurasi kanal dan secret tersendiri.

## Menjalankan dashboard Windows
```bat
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
Buka `http://localhost:8501`.

## Batasan dan risiko
- Yahoo Finance dapat terlambat/tidak lengkap dan bukan feed resmi BEI.
- Sinyal rule-based bukan prediksi pasti dan bisa salah/terlambat.
- Harga adjusted dapat berbeda dari harga transaksi yang tampil di broker.
- Rencana ATR adalah simulasi; gap, slippage, pajak, antrean order dan likuiditas tidak seluruhnya dimodelkan.
- Uji paper trading terlebih dahulu. Tidak ada eksekusi order otomatis.
