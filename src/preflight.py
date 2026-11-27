"""python main.py --check : verify keys, yfinance, Exa and every configured Apify actor with ONE small call each."""
import os
import pandas as pd
import config
from src import apify_scraper, exa_news, market_data


def run():
    since = pd.Timestamp.now("UTC") - pd.Timedelta(days=config.LOOKBACK_DAYS)
    print("== env ==")
    for k in ["APIFY_TOKEN", "EXA_API_KEY", "LLM_API_KEY", "LLM_MODEL"]:
        print(f"  {k}: {'set' if os.getenv(k) else 'MISSING'}")
    print("== yfinance (0700.HK, 005930.KS) ==")
    for t in ["0700.HK", "005930.KS"]:
        try:
            px = market_data.load_prices(t)
            print(f"  {t}: {len(px)} bars, last {px.index[-1]} close {px.Close.iloc[-1]:.2f}")
        except Exception as e:
            print(f"  {t}: FAIL {e}")
    print("== Exa ==")
    if not os.getenv("EXA_API_KEY"):
        print("  EXA_API_KEY missing")
    else:
        try:
            print(f"  {len(exa_news.search(os.environ['EXA_API_KEY'], 'Tencent', since, 3))} articles")
        except Exception as e:
            print(f"  FAIL {e}")
    print("== Apify actors ==")
    if not os.getenv("APIFY_TOKEN"):
        print("  APIFY_TOKEN missing"); return
    from apify_client import ApifyClient
    client = ApifyClient(os.environ["APIFY_TOKEN"])
    for ex, srcs in config.SOURCES.items():
        for s in srcs:
            tag = f"{ex}/{s['name']}"
            todo = list(apify_scraper.jobs(ex, s, config.TICKERS[ex], since))
            if not todo:
                print(f"  {tag}: nothing to run (set {s.get('channels_env')} in .env)"); continue
            t, ctx = todo[0]
            try:
                small = {k: 5 for k in ("maxItems", "maxResults", "maxMessages") if k in s["input"]}
                items = apify_scraper.run_actor(client, s, ctx, small)
                print(f"  {tag} ({s['actor']}): {len(items)} items")
                if items:
                    print(f"    raw keys: {sorted(items[0].keys())[:25]}")
                    r = apify_scraper.normalize(items[0], s["name"], t["ticker"] if t else "?", config.TZ[ex])
                    print("    normalized:", r if r else "FAILED (no text/timestamp found) -> adjust ALIASES")
            except Exception as e:
                print(f"  {tag}: FAIL {e}")
