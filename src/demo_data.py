"""SYNTHETIC data for offline testing only (--demo). Never use for results."""
import zlib
import numpy as np
import pandas as pd
from src.apify_scraper import COLS

TEXTS = ["Tencent rally, very bullish 看好", "삼성전자 급등 매수 각", "market crash, sell 暴跌", "하락 악재 매도", "neutral chatter today"]


def prices(ticker, seed_offset=0):
    rng = np.random.default_rng(zlib.crc32(ticker.encode()) + seed_offset)
    idx = pd.bdate_range(end=pd.Timestamp.now("UTC").normalize(), periods=800, tz="UTC")
    c = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(idx))))
    o = c * (1 + rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.007, "Low": np.minimum(o, c) * 0.993,
                         "Close": c, "Volume": rng.integers(1e6, 5e6, len(idx))}, index=idx)


def posts(tickers, since):
    rng = np.random.default_rng(1)
    rows = []
    for t in tickers:
        for _ in range(int(rng.integers(10, 60))):
            rows.append({"ts": since + pd.Timedelta(minutes=int(rng.integers(0, 10 * 24 * 60))), "ticker": t,
                         "source": rng.choice(["telegram", "lihkg"]), "author": "demo",
                         "text": str(rng.choice(TEXTS)), "likes": rng.integers(0, 200), "reposts": rng.integers(0, 20),
                         "views": rng.integers(0, 5000), "followers": rng.integers(0, 50000)})
    return pd.DataFrame(rows, columns=COLS)


def news(tickers, since):
    return pd.DataFrame([{"ts": since + pd.Timedelta(days=3), "ticker": t, "title": "demo", "url": f"http://x/{t}",
                          "text": "Analyst upgrade, strong growth"} for t in tickers])
