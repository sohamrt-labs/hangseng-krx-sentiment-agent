"""Run Apify actors per (source, keyword) and normalize items to one schema with UTC timestamps."""
import os
import re
from datetime import timedelta
import pandas as pd
import config

COLS = ["ts", "ticker", "source", "author", "text", "likes", "reposts", "views", "followers"]
ALIASES = {  # lowercase; actors name these fields differently
    "text": ["own_text", "text", "message", "content", "body", "comment", "full_text"],  # + title, see normalize
    "ts": ["date", "timestamp", "createdat", "created_at", "time", "published", "datetime", "postedat", "writtenat"],   # writtenat = Naver
    "likes": ["likes", "likecount", "like_count", "upvotes", "score", "reactions", "favoritecount"],
    "reposts": ["reposts", "shares", "retweets", "retweetcount", "forwards", "forwardcount",
                "reply_count", "replycount"],   # replies stand in for reposts where an actor has no repost count
    "views": ["views", "viewcount", "view_count", "impressions"],
    "followers": ["followers", "followercount", "author_followers", "authorfollowers", "subscribers"],
    "author": ["author", "username", "authorname", "from"],
}
_NUM = re.compile(r"^\s*([\d.,]+)\s*([kKmMbB千万萬천만]?)\s*$")
_MULT = {"k": 1e3, "m": 1e6, "b": 1e9, "千": 1e3, "천": 1e3, "万": 1e4, "萬": 1e4, "만": 1e4}


def to_number(v) -> float:
    """12, '3,400', '1.2K', '1.5万' -> float; anything else -> NaN."""
    if v is None or isinstance(v, bool):
        return float("nan")
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUM.match(str(v))
    if not m:
        return float("nan")
    try:
        return float(m.group(1).replace(",", "")) * _MULT.get(m.group(2).lower(), 1)
    except ValueError:
        return float("nan")


def to_ts(v, naive_tz: str = "UTC"):
    """Epoch seconds/ms, ISO strings, naive local strings -> tz-aware UTC Timestamp (NaT if unparseable).
    Naive timestamps are assumed to be in `naive_tz` (the exchange's local zone), not UTC."""
    if v is None or isinstance(v, bool):
        return pd.NaT
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.strip().isdigit()):
        n = float(v)
        return pd.to_datetime(n, unit="ms" if n > 1e11 else "s", utc=True, errors="coerce")
    t = pd.to_datetime(v, errors="coerce")
    if pd.isna(t):
        return pd.NaT
    if t.tzinfo is None:
        t = t.tz_localize(naive_tz, ambiguous="NaT", nonexistent="NaT")
        if pd.isna(t):
            return pd.NaT
    return t.tz_convert("UTC")


def _scalars(item: dict) -> dict:
    """Lowercased key -> scalar. Top-level keys win over nested ones (breadth-first)."""
    out, queue = {}, [item]
    while queue:
        cur = queue.pop(0)
        for k, v in cur.items():
            if isinstance(v, dict):
                queue.append(v)
            elif not isinstance(v, list) and v is not None and v != "":
                out.setdefault(str(k).lower(), v)
    return out


def _pick(flat, key):
    for k in ALIASES[key]:
        if k in flat:
            return flat[k]
    return None


def normalize(item: dict, source: str, ticker: str, naive_tz: str = "UTC"):
    flat = _scalars(item)
    parts = [str(x).strip() for x in (flat.get("title"), _pick(flat, "text")) if x not in (None, "")]
    text = ". ".join(dict.fromkeys(p for p in parts if p))        # title + body, no duplicates
    ts = to_ts(_pick(flat, "ts"), naive_tz)
    if not text or pd.isna(ts):
        return None
    return {"ts": ts, "ticker": ticker, "source": source, "author": _pick(flat, "author"),
            "text": str(text), "likes": to_number(_pick(flat, "likes")),
            "reposts": to_number(_pick(flat, "reposts")), "views": to_number(_pick(flat, "views")),
            "followers": to_number(_pick(flat, "followers"))}


def _fill(obj, ctx: dict):
    """Replace {placeholders}; a value that is exactly "{key}" keeps the ctx value's type (e.g. a list)."""
    if isinstance(obj, str):
        if obj.startswith("{") and obj.endswith("}") and obj[1:-1] in ctx:
            return ctx[obj[1:-1]]
        for k, v in ctx.items():
            obj = obj.replace("{" + k + "}", str(v))
        return obj
    if isinstance(obj, dict):
        return {k: _fill(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, ctx) for v in obj]
    return obj


def base_ctx(since) -> dict:
    return {"since_date": since.strftime("%Y-%m-%d"), "since_rel": f"{config.LOOKBACK_DAYS}d"}


def _dataset_id(run) -> str:
    """apify-client >= 2.2x returns a Run object, older versions a dict."""
    if isinstance(run, dict):
        return run["defaultDatasetId"]
    return getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId")


def run_actor(client, src: dict, ctx: dict, override: dict = None) -> list:
    run_input = _fill(src["input"], ctx)
    run_input.update(override or {})
    ids = [src["actor"]] + ([src["alt"]] if src.get("alt") else [])
    for i, actor in enumerate(ids):
        try:
            # run_timeout = max actor run time; wait_duration = how long we block for it
            run = client.actor(actor).call(run_input=run_input, run_timeout=timedelta(seconds=180),
                                           wait_duration=timedelta(seconds=240))
            break
        except Exception as e:
            if i + 1 < len(ids) and "not found" in str(e).lower():
                print(f"  [info] actor '{actor}' not found, retrying with '{ids[i + 1]}'")
                continue
            raise RuntimeError(f"actor '{actor}': {e}") from e
    if not run:
        return []
    return list(client.dataset(_dataset_id(run)).iterate_items())


def mentions(text: str, terms) -> bool:
    low = text.lower()
    for t in terms:
        t = t.lower()
        if t.isascii():
            if re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low):
                return True
        elif t in low:
            return True
    return False


def match_terms(t: dict) -> list:
    return list(t["keywords"]) + [t["name"], t["ticker"].split(".")[0]]


def jobs(ex: str, src: dict, tickers: list, since):
    """Yield (ticker_or_None, ctx) runs for one source. ticker=None => assign messages to tickers by text."""
    ctx = base_ctx(since)
    if src["scope"] == "keyword":
        for t in tickers:
            for q in t["keywords"]:
                yield t, {**ctx, "query": q}
    elif src["scope"] == "ticker":
        for t in tickers:
            yield t, {**ctx, "code": t["ticker"].split(".")[0]}
    elif src["scope"] == "channel":
        ch = config.get_channels(src["channels_env"])
        if ch:
            yield None, {**ctx, "channels": ch}


def fetch_posts(since) -> pd.DataFrame:
    token = os.getenv("APIFY_TOKEN")
    if not token:
        print("[WARN] APIFY_TOKEN missing -> no social posts will be scraped")
        return pd.DataFrame(columns=COLS)
    from apify_client import ApifyClient
    client = ApifyClient(token)
    rows, per_source, ran = [], {}, set()
    for ex, tickers in config.TICKERS.items():
        for src in config.SOURCES[ex]:
            key = f"{ex}/{src['name']}"
            per_source.setdefault(key, 0)
            if not src["actor"]:
                print(f"[skip] {key}: no actor ID configured"); continue
            todo = list(jobs(ex, src, tickers, since))
            if not todo:
                print(f"[skip] {key}: nothing to run (set {src.get('channels_env', 'config')} in .env)"); continue
            ran.add(key)
            for t, ctx in todo:
                label = t["ticker"] if t else ",".join(ctx["channels"])
                try:
                    n = 0
                    for item in run_actor(client, src, ctx):
                        if t:
                            r = normalize(item, src["name"], t["ticker"], config.TZ[ex])
                            hits = [r] if r else []
                        else:   # channel message -> every ticker it mentions
                            r = normalize(item, src["name"], None, config.TZ[ex])
                            hits = [{**r, "ticker": x["ticker"]} for x in tickers
                                    if r and mentions(r["text"], match_terms(x))]
                        rows += hits; n += len(hits)
                    per_source[key] += n
                    print(f"  {key} | {label}" + (f" '{ctx['query']}'" if "query" in ctx else "") + f": {n} posts")
                except Exception as e:
                    print(f"  [warn] {key} {label} failed: {e}")
    for key, n in per_source.items():
        if n == 0 and key in ran:
            print(f"[WARN] {key} produced 0 usable posts - run `python main.py --check`")
    df = pd.DataFrame(rows, columns=COLS)
    if df.empty:
        return df
    df = df[df.ts >= since].drop_duplicates(subset=["ticker", "source", "text", "ts"])
    return df.reset_index(drop=True)
