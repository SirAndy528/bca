import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKER = "BBCA.JK"

def indicators(df):
    x = df.copy()
    c = x["Close"]
    x["EMA20"] = c.ewm(span=20, adjust=False).mean()
    x["EMA50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI14"] = 100 - 100 / (1 + rs)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    x["MACD"] = e12 - e26
    x["MACD_SIGNAL"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["VOL_MA20"] = x["Volume"].rolling(20).mean()
    x["VOL_RATIO"] = x["Volume"] / x["VOL_MA20"].replace(0, np.nan)
    return x

def main():
    df = yf.download(TICKER, period="2y", interval="1d", auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError("Yahoo Finance tidak mengembalikan data BBCA.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    x = indicators(df).dropna(subset=["EMA20", "EMA50", "RSI14", "MACD", "MACD_SIGNAL", "VOL_RATIO"])
    if x.empty:
        raise RuntimeError("Data historis belum cukup untuk indikator.")
    r = x.iloc[-1]
    checks = {
        "Harga di atas EMA20": bool(r.Close > r.EMA20),
        "EMA20 di atas EMA50": bool(r.EMA20 > r.EMA50),
        "RSI 50–70": bool(50 <= r.RSI14 <= 70),
        "MACD di atas signal": bool(r.MACD > r.MACD_SIGNAL),
        "Volume di atas MA20": bool(r.VOL_RATIO >= 1),
    }
    score = sum(checks.values())
    if r.Close < r.EMA50 and r.MACD < r.MACD_SIGNAL:
        signal = "SELL"
        reason = "Penutupan di bawah EMA50 dan MACD di bawah garis signal."
    elif score >= 4 and r.RSI14 < 70:
        signal = "BUY"
        reason = "Minimal 4 dari 5 konfirmasi teknikal terpenuhi dan RSI belum overbought."
    else:
        signal = "WAIT"
        reason = "Konfirmasi BUY belum terpenuhi dan kondisi SELL belum terkonfirmasi."
    result = {
        "ticker": TICKER,
        "signal_date": str(x.index[-1].date()),
        "signal": signal,
        "close": round(float(r.Close), 2),
        "ema20": round(float(r.EMA20), 2),
        "ema50": round(float(r.EMA50), 2),
        "rsi14": round(float(r.RSI14), 2),
        "macd": round(float(r.MACD), 4),
        "macd_signal": round(float(r.MACD_SIGNAL), 4),
        "volume_ratio": round(float(r.VOL_RATIO), 2),
        "score": f"{score}/5",
        "checks": checks,
        "reason": reason,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance (BBCA.JK), daily adjusted OHLCV",
        "disclaimer": "Sinyal teknikal edukatif, bukan kepastian atau rekomendasi personal; verifikasi harga dan kondisi di broker."
    }
    Path("daily_signal.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
