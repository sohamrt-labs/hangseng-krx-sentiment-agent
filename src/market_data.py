"""OHLCV via yfinance (UTC index) + support/resistance."""
import os
import pandas as pd
import config

CACHE = "data/cache"


def load_prices(ticker: str, use_cache: bool = False) -> pd.DataFrame:
    path = f"{CACHE}/prices_{ticker}.csv"
    if use_cache and os.path.exists(path):
        return _read(path)
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period=config.PRICE_HISTORY, interval="1d", auto_adjust=True)
        if df.empty:
            raise ValueError("empty frame")
        idx = pd.to_datetime(df.index)
        df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")  # everything in UTC
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        os.makedirs(CACHE, exist_ok=True)
        df.to_csv(path)
        return df
    except Exception as e:
        if os.path.exists(path):
            print(f"  [warn] {ticker}: yfinance failed ({e}); using cached prices")
            return _read(path)
        raise


def _read(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def support_resistance(df: pd.DataFrame, window: int = 10) -> dict:
    """Classic pivots from the last bar + rolling window swing low/high."""
    last, recent = df.iloc[-1], df.tail(window)
    p = (last.High + last.Low + last.Close) / 3
    return {
        "pivot": round(float(p), 2),
        "support": sorted({round(float(2 * p - last.High), 2), round(float(recent.Low.min()), 2)}),
        "resistance": sorted({round(float(2 * p - last.Low), 2), round(float(recent.High.max()), 2)}),
    }
