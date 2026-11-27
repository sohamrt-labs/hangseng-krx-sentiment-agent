"""Recent news per ticker via Exa's REST API."""
import os
import requests
import pandas as pd
import config

COLS = ["ts", "ticker", "title", "url", "text"]


def search(key: str, name: str, since, n: int = 10) -> list:
    r = requests.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": key, "Content-Type": "application/json"},
        json={"query": f"{name} stock news", "numResults": n, "category": "news",
              "startPublishedDate": since.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
              "contents": {"text": {"maxCharacters": 800}}},
        timeout=40)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json().get("results", [])


def fetch_news(since) -> pd.DataFrame:
    key = os.getenv("EXA_API_KEY")
    if not key:
        print("[WARN] EXA_API_KEY missing -> no news will be fetched")
        return pd.DataFrame(columns=COLS)
    rows = []
    for tickers in config.TICKERS.values():
        for t in tickers:
            try:
                res = search(key, t["name"], since)
                for x in res:
                    rows.append({"ts": pd.to_datetime(x.get("publishedDate"), utc=True, errors="coerce"),
                                 "ticker": t["ticker"], "title": x.get("title") or "", "url": x.get("url"),
                                 "text": (x.get("title") or "") + ". " + (x.get("text") or "")})
                print(f"  {t['ticker']}: {len(res)} articles")
            except Exception as e:
                print(f"  [warn] Exa {t['ticker']} failed: {e}")
    df = pd.DataFrame(rows, columns=COLS)
    return df.dropna(subset=["ts"]).drop_duplicates(["ticker", "url"]).reset_index(drop=True)
