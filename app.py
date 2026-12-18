import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="BBCA AI Swing Analyst", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,130,150,.08); padding: 12px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.title("📈 BBCA AI Swing Analyst")
st.caption("Pemantauan teknikal harian BBCA untuk swing trading 1–4 minggu. Sinyal bersifat edukatif; tidak mengirim order ke broker.")

# --------------------------- Sidebar settings ---------------------------
with st.sidebar:
    st.header("Pengaturan strategi")
    period = st.selectbox("Periode data", ["2y", "5y", "10y"], index=1)
    capital = st.number_input("Modal (Rp)", min_value=1_000_000, max_value=10_000_000,
                              value=8_000_000, step=500_000)
    risk_pct = st.slider("Risiko maksimum per transaksi (%)", 0.25, 1.0, 1.0, 0.25) / 100
    max_alloc_pct = st.slider("Alokasi maksimum posisi (%)", 10, 50, 40, 5) / 100
    fee_pct = st.number_input("Biaya beli/jual per sisi (%)", min_value=0.0, max_value=2.0,
                              value=0.15, step=0.05) / 100
    st.caption("Ticker: BBCA.JK • Data harian dari Yahoo Finance. Periksa silang dengan aplikasi broker.")

    st.divider()
    st.subheader("NVIDIA Nemotron (opsional)")
    nvidia_key = st.text_input("NVIDIA API Key", type="password",
                               help="Kunci hanya digunakan saat Anda menekan tombol analisis. Jangan bagikan.")
    nvidia_model = st.text_input("Model ID", value="nvidia/nemotron-3.5-bolt-e4b")

# --------------------------- Data and indicators ---------------------------
@st.cache_data(ttl=900, show_spinner=False)
def load_data(selected_period):
    raw = yf.download("BBCA.JK", period=selected_period, interval="1d",
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).title() for c in raw.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in raw.columns for c in required):
        return pd.DataFrame()
    out = raw[required].copy().dropna()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna()

def add_indicators(data):
    x = data.copy()
    close = x["Close"]
    x["SMA20"] = close.rolling(20).mean()
    x["SMA50"] = close.rolling(50).mean()
    x["SMA200"] = close.rolling(200).mean()
    x["EMA20"] = close.ewm(span=20, adjust=False).mean()
    x["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACD_Signal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["MACD_Hist"] = x["MACD"] - x["MACD_Signal"]

    prev_close = close.shift(1)
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev_close).abs(),
        (x["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    x["ATR14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["VolumeMA20"] = x["Volume"].rolling(20).mean()
    x["VolumeRatio"] = x["Volume"] / x["VolumeMA20"].replace(0, np.nan)
    x["Momentum5"] = close.pct_change(5)
    x["Momentum20"] = close.pct_change(20)
    return x

def build_trade_plan(row, cash, risk_fraction, allocation_fraction, fee):
    price = float(row["Close"])
    atr = float(row["ATR14"])
    if not np.isfinite(price) or not np.isfinite(atr) or price <= 0 or atr <= 0:
        return None

    # Initial risk stop: 1.5 ATR below reference price; targets at 2R and 3R.
    stop = price - 1.5 * atr
    risk_per_share = price - stop
    tp1 = price + 2 * risk_per_share
    tp2 = price + 3 * risk_per_share

    risk_budget = cash * risk_fraction
    max_budget = cash * allocation_fraction
    risk_lots = int(risk_budget / (risk_per_share * 100 * (1 + fee)))
    capital_lots = int(max_budget / (price * 100 * (1 + fee)))
    lots = max(0, min(risk_lots, capital_lots))
    shares = lots * 100
    gross_buy = shares * price
    total_buy = gross_buy * (1 + fee)
    estimated_loss = shares * risk_per_share + total_buy * fee
    return {
        "price": price, "stop": stop, "tp1": tp1, "tp2": tp2, "atr": atr,
        "lots": lots, "shares": shares, "gross_buy": gross_buy,
        "total_buy": total_buy, "risk_budget": risk_budget,
        "estimated_loss": estimated_loss,
        "profit_tp1": shares * (tp1 - price) - (shares * tp1 * fee) - (gross_buy * fee),
        "profit_tp2": shares * (tp2 - price) - (shares * tp2 * fee) - (gross_buy * fee)
    }

def technical_signal(row):
    checks = {
        "Harga di atas EMA20": row.Close > row.EMA20,
        "EMA20 di atas EMA50": row.EMA20 > row.EMA50,
        "RSI sehat (50–70)": 50 <= row.RSI <= 70,
        "MACD di atas signal": row.MACD > row.MACD_Signal,
        "Volume di atas rata-rata": row.VolumeRatio >= 1.0,
    }
    score = sum(bool(v) for v in checks.values())
    # SELL adalah sinyal keluar/kurangi posisi bila tren melemah dan momentum bearish.
    bearish_momentum = row.MACD < row.MACD_Signal
    if row.Close < row.EMA50 and bearish_momentum:
        label = "SELL"
        color = "error"
    elif score >= 4 and row.RSI < 70:
        label = "BUY"
        color = "success"
    else:
        label = "WAIT"
        color = "warning"
    return label, score, checks, color

def nvidia_analysis(api_key, model, row, signal, score, plan):
    endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"
    plan_text = "Belum tersedia (ATR/data tidak cukup)." if plan is None else (
        f"Entry referensi Rp{plan['price']:,.0f}; stop Rp{plan['stop']:,.0f}; "
        f"TP1 Rp{plan['tp1']:,.0f}; TP2 Rp{plan['tp2']:,.0f}; "
        f"lot maksimal {plan['lots']} lot."
    )
    facts = f"""
Data BBCA.JK terakhir (harga adjusted Yahoo Finance):
Tanggal: {row.name}
Open: {row.Open:.2f}; High: {row.High:.2f}; Low: {row.Low:.2f}; Close: {row.Close:.2f}
EMA20: {row.EMA20:.2f}; EMA50: {row.EMA50:.2f}; RSI14: {row.RSI:.2f}
MACD: {row.MACD:.4f}; MACD signal: {row.MACD_Signal:.4f}
ATR14: {row.ATR14:.2f}; rasio volume vs MA20: {row.VolumeRatio:.2f}
Sinyal rule-based: {signal}; skor teknikal {score}/5.
Rencana mekanis: {plan_text}
"""
    system = (
        "Anda adalah analis teknikal edukatif untuk swing trading BBCA selama 1-4 minggu. "
        "Gunakan hanya angka yang diberikan. Jangan mengarang harga, berita, fundamental, "
        "atau data real-time. Jelaskan ketidakpastian. Bedakan sinyal teknikal dari rekomendasi. "
        "Jika sinyal tidak kuat, sarankan WAIT. Jangan menjanjikan profit. "
        "Bahas kondisi yang membatalkan skenario dan ingatkan pengguna memeriksa harga di broker."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Analisis data berikut untuk swing trading 1-4 minggu. Sajikan tren, momentum, risiko, skenario bullish/bearish, dan kesimpulan BUY/WAIT/SELL bersyarat.\\n" + facts}
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 1200,
        "stream": False
    }
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=90
    )
    if response.status_code != 200:
        raise RuntimeError(f"NVIDIA API mengembalikan HTTP {response.status_code}: {response.text[:500]}")
    body = response.json()
    return body["choices"][0]["message"]["content"]

with st.spinner("Mengambil data harga BBCA..."):
    raw = load_data(period)

if raw.empty:
    st.error("Data BBCA.JK gagal dimuat. Periksa internet atau coba lagi nanti.")
    st.stop()

df = add_indicators(raw)
valid = df.dropna(subset=["EMA20", "EMA50", "RSI", "MACD", "ATR14", "VolumeRatio"])
if valid.empty:
    st.error("Data belum cukup untuk menghitung indikator.")
    st.stop()

latest = valid.iloc[-1]
signal, score, checks, signal_color = technical_signal(latest)
plan = build_trade_plan(latest, capital, risk_pct, max_alloc_pct, fee_pct)

# --------------------------- Main summary ---------------------------
a, b, c, d = st.columns(4)
a.metric("Harga penutupan terakhir", f"Rp{latest.Close:,.0f}")
b.metric("RSI 14", f"{latest.RSI:.1f}")
c.metric("ATR 14", f"Rp{latest.ATR14:,.0f}")
d.metric("Skor teknikal", f"{score}/5")

if signal == "BUY":
    st.success("BUY — kondisi teknikal memenuhi kriteria sistem. Konfirmasi harga, likuiditas, dan rencana risiko di broker.")
elif signal == "SELL":
    st.error("SELL — tren dan momentum melemah menurut aturan sistem. Evaluasi posisi terbuka; jangan anggap ini eksekusi otomatis.")
else:
    st.warning("WAIT — belum ada konfirmasi BUY atau SELL yang cukup. Tunggu data harian berikutnya.")

st.caption(f"Data terakhir: {df.index[-1].strftime('%d-%m-%Y')} • Sumber: Yahoo Finance • Data dapat tertunda atau berubah.")
st.info("Pemantauan harian: sinyal dihitung ulang dari candle harian terakhir yang tersedia setiap kali dashboard dibuka/di-refresh. Untuk pemeriksaan terjadwal saat dashboard tertutup, gunakan workflow otomatis di folder .github/workflows.")

# --------------------------- Tabs ---------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Grafik & indikator", "🎯 Rencana swing", "🧠 Analisis Nemotron", "ℹ️ Metodologi & risiko"
])

with tab1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low,
                                 close=df.Close, name="BBCA"), row=1, col=1)
    for col, color in [("EMA20", "#f59e0b"), ("EMA50", "#3b82f6"), ("SMA200", "#a855f7")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                 line=dict(width=1.4, color=color)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df.RSI, name="RSI14",
                             line=dict(color="#10b981")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)
    fig.update_layout(height=680, xaxis_rangeslider_visible=False,
                      legend_orientation="h", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Konfirmasi indikator")
    for name, passed in checks.items():
        st.write(("✅ " if passed else "▫️ ") + name)
    st.caption("Indikator dihitung dari data historis. Tidak memprediksi masa depan secara pasti.")

with tab2:
    st.subheader("Rencana transaksi berbasis ATR")
    st.write("Rencana ini adalah simulasi berdasarkan penutupan terakhir, bukan order aktif.")
    if plan is None:
        st.warning("Belum cukup data untuk menghitung rencana transaksi.")
    else:
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Entry referensi", f"Rp{plan['price']:,.0f}")
        x2.metric("Stop loss indikatif", f"Rp{plan['stop']:,.0f}")
        x3.metric("Take profit 1 (2R)", f"Rp{plan['tp1']:,.0f}")
        x4.metric("Take profit 2 (3R)", f"Rp{plan['tp2']:,.0f}")

        p1, p2, p3 = st.columns(3)
        p1.metric("Lot maksimal", f"{plan['lots']} lot")
        p2.metric("Dana beli termasuk fee", f"Rp{plan['total_buy']:,.0f}")
        p3.metric("Batas risiko anggaran", f"Rp{plan['risk_budget']:,.0f}")

        st.write(f"Estimasi rugi sampai stop (termasuk estimasi fee): **Rp{plan['estimated_loss']:,.0f}**")
        st.write(f"Estimasi hasil jika TP1 tercapai setelah fee: **Rp{plan['profit_tp1']:,.0f}**")
        st.write(f"Estimasi hasil jika TP2 tercapai setelah fee: **Rp{plan['profit_tp2']:,.0f}**")
        if plan["lots"] == 0:
            st.warning("Dengan modal, risiko, dan harga saat ini, ukuran posisi minimum 1 lot tidak memenuhi batas. Jangan dipaksakan.")
        if plan["estimated_loss"] > plan["risk_budget"] * 1.10:
            st.warning("Estimasi risiko melebihi anggaran risiko. Turunkan ukuran posisi atau tunggu setup lain.")
        st.info("Perhitungan memakai 1 lot = 100 saham, fee beli/jual yang Anda masukkan, dan stop awal 1,5 ATR. Gap harga, slippage, pajak, dan perubahan biaya dapat membuat hasil aktual berbeda.")

with tab3:
    st.subheader("Analisis AI menggunakan NVIDIA Nemotron")
    st.write("Nemotron menjelaskan indikator yang dihitung aplikasi. Model tidak mengambil data pasar sendiri.")
    if not nvidia_key:
        st.info("Masukkan NVIDIA API Key di sidebar untuk mengaktifkan analisis AI. Tanpa API key, dashboard teknikal tetap berfungsi.")
    if st.button("Jalankan analisis Nemotron", type="primary", disabled=not bool(nvidia_key)):
        try:
            with st.spinner("Menghubungi NVIDIA Nemotron..."):
                answer = nvidia_analysis(nvidia_key, nvidia_model.strip(), latest, signal, score, plan)
            st.markdown(answer)
        except requests.exceptions.Timeout:
            st.error("Permintaan ke NVIDIA timeout. Coba lagi beberapa saat.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Gagal terhubung ke NVIDIA: {exc}")
        except Exception as exc:
            st.error(f"Analisis gagal: {exc}")
    st.caption("API key tidak disimpan ke file proyek. Untuk hosting publik, pindahkan key ke Streamlit Secrets/environment variable dan jangan meminta pengunjung memasukkan key pribadi.")

with tab4:
    st.subheader("Metodologi")
    st.markdown("""
- **Data:** BBCA.JK harian dari Yahoo Finance melalui yfinance; bukan feed resmi BEI.
- **Tren:** EMA20 dan EMA50; SMA200 sebagai konteks tren lebih panjang.
- **Momentum:** RSI14 dan MACD.
- **Volume:** volume harian dibanding rata-rata 20 hari.
- **Risiko:** ATR14; stop indikatif 1,5 ATR dari harga referensi.
- **Target:** TP1 pada 2R dan TP2 pada 3R. Target bukan prediksi harga.
- **Ukuran posisi:** risiko uang dibatasi oleh persentase modal dan alokasi maksimum; pembelian dibulatkan ke lot 100 saham.
- **AI:** NVIDIA Nemotron merangkum data indikator yang disediakan aplikasi; bukan sumber harga.
""")
    st.subheader("Batasan dan keselamatan")
    st.markdown("""
1. Tidak ada sistem yang menjamin profit.
2. Data Yahoo Finance dapat terlambat, tidak lengkap, atau mengalami penyesuaian.
3. Stop loss tidak menjamin eksekusi tepat pada harga stop ketika terjadi gap atau volatilitas tinggi.
4. Aplikasi ini belum memasukkan seluruh pajak, slippage dinamis, antrean order, berita, laporan keuangan terverifikasi, atau data broker.
5. Tidak ada integrasi broker dan aplikasi tidak mengirim order.
6. Uji strategi pada paper trading dan verifikasi harga/biaya melalui broker sebelum mempertimbangkan transaksi nyata.
""")
    st.warning("Aplikasi ini untuk edukasi dan riset, bukan rekomendasi investasi atau nasihat keuangan.")

st.divider()
st.caption("BBCA AI Swing Analyst • Versi 2.0 • Disiplin risiko lebih penting daripada mengejar setiap peluang.")
