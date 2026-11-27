"""End-to-end orchestrator.  python main.py            -> live (Apify + Exa + yfinance)
                              python main.py --use-cache -> reuse cached scrapes/prices
                              python main.py --demo      -> synthetic data, offline smoke test"""
import argparse, json, os, sys
from datetime import datetime, timedelta, timezone
import pandas as pd
import config
from src import market_data, sentiment_agent, predictor, report_generator
from src.apify_scraper import COLS as POST_COLS
from src.exa_news import COLS as NEWS_COLS

CACHE = "data/cache"


def _load(name, cols):
    p, empty = f"{CACHE}/{name}.json", pd.DataFrame(columns=cols)
    if not os.path.exists(p):
        return empty
    try:
        df = pd.read_json(p, orient="records", dtype=False)
    except ValueError:
        return empty
    if df.empty:
        return empty
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def _save(df, name):
    os.makedirs(CACHE, exist_ok=True)
    df.to_json(f"{CACHE}/{name}.json", orient="records", date_format="iso", force_ascii=False)


def make_signal(sent, pred, sr, price):
    """Blend model P(up) with sentiment. Sentiment weight scales with data volume (up to 0.4, or 0.7 when the
    walk-forward model failed to beat its naive baseline, in which case the model is also halved)."""
    notes = []
    reliable = pred["metrics"]["reliable"]
    p = (pred["prob_up"] - 0.5) * 2
    if not reliable:
        p *= 0.5
        notes.append("model did not beat naive baseline OOS (down-weighted)")
    s = sent["score"] if sent["score"] is not None else 0.0
    w = (0.4 if reliable else 0.7) * sent["confidence"]
    combined = (1 - w) * p + w * s
    pos = "Long" if combined > 0.1 else "Short" if combined < -0.1 else "Hold"
    above = [r for r in sr["resistance"] if r >= price]
    below = [x for x in sr["support"] if x <= price]
    if pos == "Long" and above and min(above) <= price * 1.01:
        pos = "Hold"; notes.append("within 1% of resistance")
    if pos == "Short" and below and max(below) >= price * 0.99:
        pos = "Hold"; notes.append("within 1% of support")
    if sent["score"] is not None and p * s < 0 and abs(s) > 0.15 and abs(p) > 0.05:
        notes.append("sentiment and model disagree")
    return pos, round(combined, 3), notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM; use the fast keyword scorer")
    ap.add_argument("--check", action="store_true", help="pre-flight test of keys, APIs and Apify actors")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if a.no_llm:
        os.environ.pop("LLM_API_KEY", None)
    if a.check:
        from src import preflight
        return preflight.run()
    now = datetime.now(timezone.utc)
    since = pd.Timestamp(now - timedelta(days=config.LOOKBACK_DAYS))
    all_t = [t["ticker"] for ts in config.TICKERS.values() for t in ts]
    os.makedirs("outputs", exist_ok=True)

    # 1. ingest
    if a.demo:
        from src import demo_data
        posts, news = demo_data.posts(all_t, since), demo_data.news(all_t, since)
    elif a.use_cache:
        posts, news = _load("posts", POST_COLS), _load("news", NEWS_COLS)
    else:
        from src import apify_scraper, exa_news
        print("Scraping social posts (Apify)...")
        posts = apify_scraper.fetch_posts(since); _save(posts, "posts")
        print("Fetching news (Exa)...")
        news = exa_news.fetch_news(since); _save(news, "news")
    print(f"posts={len(posts)} news={len(news)}")

    results, failed = [], []
    for ex, tickers in config.TICKERS.items():
        for t in tickers:
            tk = t["ticker"]
            print(f"[{ex}] {tk}")
            try:
                if a.demo:
                    from src import demo_data
                    px = demo_data.prices(tk)
                else:
                    px = market_data.load_prices(tk, a.use_cache)
                sr = market_data.support_resistance(px)
                price = round(float(px.Close.iloc[-1]), 2)
                sent = sentiment_agent.score_ticker(posts[posts.ticker == tk] if len(posts) else posts,
                                                    news[news.ticker == tk] if len(news) else news, t["name"])
                pred = predictor.predict_next(px)
                if "error" in pred:
                    raise ValueError(pred["error"])
                pos, comb, notes = make_signal(sent, pred, sr, price)
                tp = posts[posts.ticker == tk] if len(posts) else posts
                span = round((tp.ts.max() - tp.ts.min()).total_seconds() / 86400, 1) if len(tp) else None
                if len(tp) and span < 3:
                    notes.append(f"social posts cover only {span} days of the {config.LOOKBACK_DAYS}-day window")
                if not len(tp):
                    notes.append("no social posts for this ticker")
                elif len(tp) < 5:
                    notes.append(f"only {len(tp)} social post(s); sentiment is mainly news-driven")
                m = pred["metrics"]

                # align daily sentiment with price bars (UTC bars -> local trading date)
                ds = sentiment_agent.daily_sentiment(sent["scored_posts"], config.TZ[ex])
                bars = px.tail(30).copy()
                bars["date"] = bars.index.tz_convert(config.TZ[ex]).date
                bars.reset_index().merge(ds, on="date", how="left").to_csv(f"outputs/aligned_{tk}.csv", index=False)

                results.append({
                    "exchange": ex, "ticker": tk, "asset_name": t["name"], "current_price": price,
                    "sentiment_score": sent["score"], "direction": sent["direction"],
                    "confidence": sent["confidence"], "mentions_posts": sent["mentions_posts"],
                    "mentions_news": sent["mentions_news"], "posts_scored": sent["posts_scored"], "posts_span_days": span, "sentiment_by_source": sent["by_source"],
                    "scoring_method": sent["method"], "position": pos, "combined_signal": comb,
                    "pred_prob_up": pred["prob_up"], "pred_return_t1": pred["pred_return"],
                    "pred_price_t1": pred["pred_price"], "support": sr["support"], "resistance": sr["resistance"],
                    "dir_acc_oos": m["dir_acc"], "baseline_acc": m["baseline_acc"], "rmse": m["rmse"],
                    "mae": m["mae"], "sharpe_oos": m["sharpe_oos"], "model_reliable": m["reliable"],
                    "oos_days": m["oos_days"], "notes": notes,
                    "rationale": (f"Sentiment {sent['direction']} ({sent['score']}, n={sent['mentions_posts']}p/"
                                  f"{sent['mentions_news']}n); P(up)={pred['prob_up']:.0%}, OOS acc {m['dir_acc']:.0%} vs "
                                  f"baseline {m['baseline_acc']:.0%}. " + "; ".join(notes))})
            except Exception as e:
                print(f"  [error] {tk}: {e}")
                failed.append({"ticker": tk, "error": str(e)})
    if failed:
        with open("outputs/errors.json", "w") as f:
            json.dump(failed, f, indent=2)
        print(f"[WARN] {len(failed)} ticker(s) failed -> outputs/errors.json")
    if not results:
        raise SystemExit("No results produced.")
    show = ["ticker", "mentions_posts", "mentions_news", "posts_span_days", "sentiment_score", "direction",
            "position", "pred_prob_up", "dir_acc_oos", "baseline_acc", "model_reliable"]
    print(pd.DataFrame(results)[show].to_string(index=False))
    report_generator.generate(
        results, "outputs",
        "HengSeng / KRX Sentiment Price Prediction" + (" - DEMO (SYNTHETIC DATA)" if a.demo else ""),
        "SYNTHETIC DATA - pipeline smoke test only." if a.demo else "")
    print("Done -> outputs/report.html, results.csv, results.json")


if __name__ == "__main__":
    main()
