"""Multilingual sentiment: LLM scoring (EN / Traditional Chinese / Korean) with a crude lexicon fallback,
weighted by engagement and author reach."""
import json, os, re
import numpy as np
import pandas as pd
import requests

POS = ["surge", "surged", "rally", "bullish", "beat", "upgrade", "upgraded", "buy", "buying", "strong", "growth",
       "record", "breakout", "看好", "大升", "利好", "買入", "买入", "突破", "上升", "상승", "호재", "매수", "급등", "강세", "신고가", "떡상", "가즈아", "상한가", "반등", "폭등", "불기둥",
       "急升", "飆升", "爆升", "睇好"]
NEG = ["plunge", "plunged", "drop", "dropped", "bearish", "miss", "missed", "downgrade", "downgraded", "sell",
       "selling", "weak", "crash", "crashed", "lawsuit", "fall", "falling", "看淡", "利淡", "沽出", "賣出", "卖出",
       "暴跌", "下跌", "하락", "악재", "매도", "급락", "약세", "손절", "떡락", "물렸", "하한가", "폭락", "설거지", "물타기",
       "急跌", "插水", "大跌", "跌停"]


def _compile(words):
    asc = [re.escape(w) for w in words if w.isascii()]
    oth = [re.escape(w) for w in words if not w.isascii()]
    parts = ([r"\b(?:" + "|".join(asc) + r")\b"] if asc else []) + (["|".join(oth)] if oth else [])
    return re.compile("|".join(parts), re.I)


_POS_RE, _NEG_RE = _compile(POS), _compile(NEG)


def lexicon_score(text: str) -> float:
    p, n = len(_POS_RE.findall(text)), len(_NEG_RE.findall(text))
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def _extract_scores(text: str, n: int):
    """Last JSON array of exactly n numbers found in `text` (handles code fences and reasoning preambles)."""
    for m in reversed(re.findall(r"\[[^\[\]]*\]", text or "", re.S)):
        try:
            arr = json.loads(m)
        except ValueError:
            continue
        if len(arr) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in arr):
            return [float(np.clip(x, -1, 1)) for x in arr]
    return None


def _llm_batch(texts, name):
    key = os.getenv("LLM_API_KEY")
    model = (os.getenv("LLM_MODEL") or "").split()[:1]          # tolerate pasted duplicates / stray spaces
    if not key or not model:
        return None
    base = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    numbered = "\n".join(f"{i+1}. {t[:400]!r}" for i, t in enumerate(texts))
    prompt = (f"Score each numbered text for sentiment toward the stock {name} from -1 (very bearish) "
              f"to 1 (very bullish); 0 if irrelevant or neutral. Texts may be English, Traditional Chinese/"
              f"Cantonese or Korean. Reply ONLY with a JSON array of {len(texts)} numbers, no explanation.\n\n{numbered}")
    try:
        r = requests.post(f"{base}/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model[0], "temperature": 0, "max_tokens": 3000,
                                "messages": [{"role": "user", "content": prompt}]})
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:150]}")
        choice = r.json()["choices"][0]
        msg = choice.get("message") or {}
        # reasoning models may leave `content` empty and answer in a reasoning field
        text = msg.get("content") or msg.get("reasoning") or msg.get("reasoning_content") or ""
        scores = _extract_scores(text, len(texts))
        if scores:
            return scores
        print(f"  [warn] LLM reply had no usable score array (finish={choice.get('finish_reason')}, "
              f"{len(text)} chars); lexicon fallback for this batch")
    except Exception as e:
        print(f"  [warn] LLM scoring failed ({e}); lexicon fallback for this batch")
    return None


def score_texts(texts, name, batch=15):
    out, methods = [], set()
    nb = -(-len(texts) // batch)
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        if os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"):
            print(f"    {name}: LLM batch {i // batch + 1}/{nb}", flush=True)
        res = _llm_batch(chunk, name)
        methods.add("llm" if res else "lexicon")
        out += res if res else [lexicon_score(t) for t in chunk]
    return out, "+".join(sorted(methods)) if methods else "none"


def weights(df: pd.DataFrame) -> pd.Series:
    """Engagement x author reach; missing counts count as 0. Always >= 1."""
    f = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0).astype(float)
    eng = f("likes") + 2 * f("reposts") + 0.1 * f("views")
    return (1 + np.log1p(eng)) * np.log10(10 + f("followers"))


def score_ticker(posts: pd.DataFrame, news: pd.DataFrame, name: str) -> dict:
    res = {"mentions_posts": len(posts), "mentions_news": len(news), "posts_scored": 0, "post_score": None,
           "news_score": None, "method": "none", "by_source": {}, "scored_posts": None}
    if len(posts):
        posts = posts.copy()
        posts["w"] = weights(posts)
        cap = int(os.getenv("MAX_LLM_POSTS") or 45)
        if len(posts) > cap:                       # keep the most influential posts: they dominate the weighted mean
            posts = posts.nlargest(cap, "w")
        res["posts_scored"] = len(posts)
        posts["sent"], res["method"] = score_texts(posts.text.tolist(), name)
        res["post_score"] = float(np.average(posts.sent, weights=posts.w))
        res["by_source"] = {s: round(float(np.average(g.sent, weights=g.w)), 3) for s, g in posts.groupby("source")}
        res["scored_posts"] = posts
    if len(news):
        news = news.copy()
        news["sent"], m = score_texts(news.text.tolist(), name)
        res["news_score"] = float(news.sent.mean())
        if res["method"] == "none":
            res["method"] = m
    p, n = res["post_score"], res["news_score"]
    if p is not None and n is not None:
        # shrinkage: a handful of posts must not outweigh 10 news articles (1 post -> ~6% weight, 100 -> ~64%)
        wp = 0.7 * res["mentions_posts"] / (res["mentions_posts"] + 10)
        score = wp * p + (1 - wp) * n
    else:
        score = p if p is not None else n
    res["score"] = None if score is None else round(float(score), 3)
    res["direction"] = ("Neutral" if score is None else "Bullish" if score > 0.15
                        else "Bearish" if score < -0.15 else "Neutral")
    res["confidence"] = round(min(1.0, (len(posts) + len(news)) / 40), 2)   # data volume only, not accuracy
    return res


def daily_sentiment(scored_posts, tz: str) -> pd.DataFrame:
    """Per local calendar date weighted sentiment + mention count, to merge onto price bars."""
    if scored_posts is None or scored_posts.empty:
        return pd.DataFrame(columns=["date", "sent_mean", "mentions"])
    d = scored_posts.copy()
    d["date"] = d.ts.dt.tz_convert(tz).dt.date
    d["sw"] = d.sent * d.w
    g = d.groupby("date").agg(sw=("sw", "sum"), w=("w", "sum"), mentions=("sent", "size"))
    g["sent_mean"] = g.sw / g.w
    return g[["sent_mean", "mentions"]].reset_index()
