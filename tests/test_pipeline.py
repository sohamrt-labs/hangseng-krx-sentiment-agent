import json, os, sys, types
import numpy as np
import pandas as pd
import pytest
import config
from src import apify_scraper as ap, exa_news, market_data, predictor, sentiment_agent as sa
import main


def walk(n=900, seed=0, phi=0.0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + rng.normal(0, 0.01)
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range(end="2026-11-20", periods=n, tz="UTC")
    return pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * 0.995, "Close": c,
                         "Volume": np.full(n, 1e6)}, index=idx)


# ---- normalization -------------------------------------------------------
def test_to_number():
    assert ap.to_number("1.2K") == 1200 and ap.to_number("3,400") == 3400 and ap.to_number("1.5万") == 15000
    assert np.isnan(ap.to_number(None)) and np.isnan(ap.to_number("abc")) and ap.to_number(7) == 7


def test_to_ts():
    assert ap.to_ts(1763600000) == pd.Timestamp("2025-11-20T00:53:20Z")
    assert ap.to_ts(1763600000000) == ap.to_ts(1763600000)                       # ms == s
    assert ap.to_ts("2026-11-20T10:00:00Z") == pd.Timestamp("2026-11-20T10:00Z")
    assert ap.to_ts("2026-11-20 10:00", "Asia/Seoul") == pd.Timestamp("2026-11-20T01:00Z")   # naive = local
    assert pd.isna(ap.to_ts("garbage")) and pd.isna(ap.to_ts(None))


def test_normalize_nested():
    item = {"text": "hi", "date": "2026-11-20 10:00", "stats": {"likeCount": "1.2K", "views": 500},
            "user": {"username": "bob", "followers": 1000}}
    r = ap.normalize(item, "telegram", "0700.HK", "Asia/Hong_Kong")
    assert r["likes"] == 1200 and r["views"] == 500 and r["followers"] == 1000 and r["author"] == "bob"
    assert r["ts"] == pd.Timestamp("2026-11-20T02:00Z")
    assert ap.normalize({"text": "no date"}, "s", "t") is None


# ---- sentiment -----------------------------------------------------------
def test_lexicon():
    assert sa.lexicon_score("great rally, bullish") > 0 and sa.lexicon_score("삼성전자 급락 매도") < 0
    assert sa.lexicon_score("the mission statement and buyback") == 0          # no substring false positives


def test_weights_and_empty_inputs():
    df = pd.DataFrame({"likes": [0, 1000, np.nan], "reposts": [0, 50, None], "views": [0, 1e5, None],
                       "followers": [0, 1e6, None]})
    w = sa.weights(df)
    assert w[1] > w[0] >= 1 and not w.isna().any()
    out = sa.score_ticker(pd.DataFrame(columns=ap.COLS), pd.DataFrame(columns=exa_news.COLS), "X")
    assert out["score"] is None and out["direction"] == "Neutral" and out["confidence"] == 0


def test_score_ticker_and_daily():
    posts = pd.DataFrame({"ts": pd.to_datetime(["2026-11-19T16:30Z", "2026-11-20T02:00Z"], utc=True),
                          "ticker": "A", "source": ["telegram", "lihkg"], "text": ["bullish rally", "crash sell"],
                          "likes": [10, 0], "reposts": [0, 0], "views": [0, 0], "followers": [100, 0]})
    r = sa.score_ticker(posts, pd.DataFrame(columns=exa_news.COLS), "A")
    assert r["mentions_posts"] == 2 and set(r["by_source"]) == {"telegram", "lihkg"}
    d = sa.daily_sentiment(r["scored_posts"], "Asia/Hong_Kong")        # 16:30Z = 00:30 HKT next day
    assert len(d) == 1 and d.mentions.iloc[0] == 2


def test_llm_paths(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k"); monkeypatch.setenv("LLM_MODEL", "m")
    reply = lambda txt: types.SimpleNamespace(status_code=200, text="", raise_for_status=lambda: None,
                                              json=lambda: {"choices": [{"message": {"content": txt}}]})
    monkeypatch.setattr(sa.requests, "post", lambda *a, **k: reply('```json\n[0.5, -2]\n```'))
    assert sa._llm_batch(["a", "b"], "X") == [0.5, -1.0]                       # fenced + clipped
    monkeypatch.setattr(sa.requests, "post", lambda *a, **k: reply("[0.1]"))
    assert sa._llm_batch(["a", "b"], "X") is None                              # length mismatch -> fallback
    s, m = sa.score_texts(["bullish", "sell"], "X")
    assert m == "lexicon" and s[0] > 0 > s[1]


# ---- model ---------------------------------------------------------------
def test_features_do_not_leak_future():
    df = walk(400); df2 = df.copy()
    df2.iloc[-50:, :] *= 3                                                     # alter the future
    X1, _ = predictor.build_features(df); X2, _ = predictor.build_features(df2)
    pd.testing.assert_frame_equal(X1.iloc[:-50], X2.iloc[:-50])


def test_model_learns_real_signal_and_rejects_noise():
    good = predictor.predict_next(walk(1500, seed=1, phi=0.3))["metrics"]       # autocorrelated returns
    assert good["dir_acc"] > good["baseline_acc"] and good["reliable"]
    noise = predictor.predict_next(walk(1500, seed=2, phi=0.0))["metrics"]
    assert 0.44 < noise["dir_acc"] < 0.57
    assert "error" in predictor.predict_next(walk(100))


def test_make_signal():
    pred = {"prob_up": 0.5, "metrics": {"reliable": False}}
    sr = {"support": [90.0], "resistance": [120.0]}
    strong = {"score": 0.6, "confidence": 1.0}
    assert main.make_signal(strong, pred, sr, 100)[0] == "Long"                # sentiment can now drive a call
    assert main.make_signal({"score": -0.6, "confidence": 1.0}, pred, sr, 100)[0] == "Short"
    assert main.make_signal(strong, pred, sr, 119.5)[0] == "Hold"              # near resistance
    assert main.make_signal({"score": 0.6, "confidence": 0.1}, pred, sr, 100)[0] == "Hold"   # too little data
    assert main.make_signal(strong, pred, {"support": [90.0], "resistance": [95.0]}, 100)[0] == "Long"  # broke out


# ---- I/O with mocked services ---------------------------------------------
def test_load_empty_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); os.makedirs("data/cache")
    open("data/cache/posts.json", "w").write("[]")
    df = main._load("posts", ap.COLS)
    assert df.empty and "ts" in df.columns and main._load("missing", ap.COLS).empty


def test_fetch_posts_mocked(monkeypatch):
    now = int(pd.Timestamp.now("UTC").timestamp())
    seen = []

    class Client:
        def __init__(self, token): pass
        def actor(self, actor_id):
            def call(run_input=None, run_timeout=None, wait_duration=None, max_items=None):
                seen.append((actor_id, run_input))
                return types.SimpleNamespace(default_dataset_id=actor_id)      # new-style Run object
            return types.SimpleNamespace(call=call)
        def dataset(self, ds):
            data = {
                "x/lihkg": [{"title": "騰訊 大升", "own_text": "睇好", "created_at": "2099-01-01T00:00:00Z", "like_count": 5},
                            {"title": "old", "created_at": "2001-01-01T00:00:00Z"}],
                "x/tg": [{"text": "今日騰訊同0700都升", "date": now - 3600, "views": "2K"},
                         {"text": "完全無關", "date": now - 3600}],
                "x/naver": [{"title": "삼성전자 급등", "text": "매수", "time": "2099-01-01 10:00", "likes": 3}]}
            return types.SimpleNamespace(iterate_items=lambda: iter(data[ds]))
    monkeypatch.setitem(sys.modules, "apify_client", types.SimpleNamespace(ApifyClient=Client))
    monkeypatch.setenv("APIFY_TOKEN", "t"); monkeypatch.setenv("TELEGRAM_CHANNELS_HKEX", "@chan1, chan2")
    monkeypatch.delenv("TELEGRAM_CHANNELS_KRX", raising=False)                      # unset -> skipped
    monkeypatch.setitem(config.SOURCES, "HKEX", [
        {"name": "lihkg", "scope": "keyword", "actor": "x/lihkg",
         "input": {"mode": "search", "keywords": ["{query}"], "dateFrom": "{since_rel}", "maxItems": 50}},
        {"name": "telegram", "scope": "channel", "channels_env": "TELEGRAM_CHANNELS_HKEX", "actor": "x/tg",
         "input": {"channels": "{channels}", "maxMessages": 300}}])
    monkeypatch.setitem(config.SOURCES, "KRX", [
        {"name": "naver", "scope": "ticker", "actor": "x/naver",
         "input": {"stocks": ["{code}"], "dateFrom": "{since_date}", "maxResults": 100}},
        {"name": "telegram", "scope": "channel", "channels_env": "TELEGRAM_CHANNELS_KRX", "actor": "x/tg", "input": {}}])
    df = ap.fetch_posts(pd.Timestamp.now("UTC") - pd.Timedelta(days=10))

    runs = {}
    for aid, inp in seen: runs.setdefault(aid, []).append(inp)
    assert {"mode": "search", "keywords": ["騰訊"], "dateFrom": "10d", "maxItems": 50} in runs["x/lihkg"]
    assert runs["x/tg"] == [{"channels": ["chan1", "chan2"], "maxMessages": 300}]       # list kept as list, @ stripped
    assert {"stocks": ["005930"], "dateFrom": pd.Timestamp.now("UTC").tz_convert(None).strftime("%Y-%m-%d"),
            "maxResults": 100}["stocks"] in [i["stocks"] for i in runs["x/naver"]]
    tencent = df[df.ticker == "0700.HK"]
    assert set(tencent.source) == {"lihkg", "telegram"}                                  # tg msg matched by keyword
    assert tencent[tencent.source == "lihkg"].text.iloc[0] == "騰訊 大升. 睇好"           # title + body combined
    assert (df[df.source == "telegram"].ticker == "0700.HK").all()                       # unrelated msg dropped
    assert df[df.source == "telegram"].views.iloc[0] == 2000
    assert "old" not in df.text.tolist()                                                  # outside 10-day window
    sam = df[df.ticker == "005930.KS"]
    assert len(sam) == 1 and sam.source.iloc[0] == "naver" and sam.likes.iloc[0] == 3


def test_fill_and_mentions():
    assert ap._fill({"a": "{channels}", "b": "x-{q}"}, {"channels": ["c"], "q": 1}) == {"a": ["c"], "b": "x-1"}
    assert ap.mentions("buy Tencent now", ["tencent"]) and not ap.mentions("tencentx", ["tencent"])
    assert ap.mentions("騰訊升", ["騰訊"]) and not ap.mentions("0700123", ["0700"])


def test_fetch_posts_without_token(monkeypatch):
    monkeypatch.delenv("APIFY_TOKEN", raising=False)
    assert ap.fetch_posts(pd.Timestamp.now("UTC")).empty


def test_exa_mocked(monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k")
    res = {"results": [{"publishedDate": "2026-11-20T00:00:00.000Z", "title": "T", "url": "http://x", "text": "body"}]}
    monkeypatch.setattr(exa_news.requests, "post", lambda *a, **k: types.SimpleNamespace(
        status_code=200, json=lambda: res, text=""))
    df = exa_news.fetch_news(pd.Timestamp("2026-11-10", tz="UTC"))
    assert len(df) == 10 and df.ticker.nunique() == 10                         # same URL kept per ticker
    monkeypatch.setattr(exa_news.requests, "post", lambda *a, **k: types.SimpleNamespace(
        status_code=401, json=lambda: {}, text="bad key"))
    assert exa_news.fetch_news(pd.Timestamp("2026-11-10", tz="UTC")).empty     # fails soft


def test_load_prices_mocked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = walk(30); raw.index = raw.index.tz_localize(None).tz_localize("Asia/Hong_Kong")
    fake = types.SimpleNamespace(Ticker=lambda t: types.SimpleNamespace(history=lambda **k: raw))
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    px = market_data.load_prices("0700.HK")
    assert str(px.index.tz) == "UTC" and os.path.exists("data/cache/prices_0700.HK.csv")
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(
        Ticker=lambda t: (_ for _ in ()).throw(RuntimeError("net down"))))
    assert len(market_data.load_prices("0700.HK")) == len(px)                  # falls back to cache
    sr = market_data.support_resistance(px)
    assert sr["support"][0] <= px.Close.iloc[-1] <= sr["resistance"][-1]


def test_end_to_end_demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(sys, "argv", ["main.py", "--demo"])
    main.main()
    res = json.load(open("outputs/results.json"))
    assert len(res) == 10 and os.path.getsize("outputs/report.html") > 10000
    assert all("posts_span_days" in r for r in res)
    assert {r["position"] for r in res} <= {"Long", "Short", "Hold"}


def test_dataset_id_old_and_new_client():
    assert ap._dataset_id({"defaultDatasetId": "d1"}) == "d1"
    assert ap._dataset_id(types.SimpleNamespace(default_dataset_id="d2")) == "d2"


def test_actor_id_validation(monkeypatch, capsys):
    monkeypatch.setenv("X_ACTOR", "3")
    assert config.actor_id("X_ACTOR", "a/b") == "a/b" and "not a valid actor ID" in capsys.readouterr().out
    monkeypatch.setenv("X_ACTOR", "user/my-actor"); assert config.actor_id("X_ACTOR", "a/b") == "user/my-actor"
    monkeypatch.setenv("X_ACTOR", ""); assert config.actor_id("X_ACTOR", "a/b") == "a/b"


def test_run_actor_falls_back_to_alt_id():
    calls = []

    class Client:
        def actor(self, aid):
            def call(run_input=None, run_timeout=None, wait_duration=None, max_items=None):
                calls.append(aid)
                if aid == "bad/name": raise RuntimeError("Actor was not found")
                return types.SimpleNamespace(default_dataset_id="d")
            return types.SimpleNamespace(call=call)
        def dataset(self, _): return types.SimpleNamespace(iterate_items=lambda: iter([{"a": 1}]))
    out = ap.run_actor(Client(), {"actor": "bad/name", "alt": "ALT", "input": {}}, {})
    assert out == [{"a": 1}] and calls == ["bad/name", "ALT"]
    with pytest.raises(RuntimeError, match="bad/name"):
        ap.run_actor(Client(), {"actor": "bad/name", "input": {}}, {})


def test_normalize_real_naver_item():
    item = {"author": "a", "likes": 3, "dislikes": 1, "views": 120, "stockCode": "005930", "title": "삼성전자 급등",
            "text": "매수 추천", "writtenAt": "2026-11-25 14:03:00", "scrapedAt": "2026-11-26T10:33:07Z"}
    r = ap.normalize(item, "naver", "005930.KS", "Asia/Seoul")
    assert r["ts"] == pd.Timestamp("2026-11-25T05:03:00Z") and r["views"] == 120 and r["text"] == "삼성전자 급등. 매수 추천"
    item["writtenAt"] = "2026-11-25T14:03:00+09:00"
    assert ap.normalize(item, "naver", "005930.KS", "Asia/Seoul")["ts"] == pd.Timestamp("2026-11-25T05:03:00Z")


def test_normalize_real_lihkg_item():
    item = {"title": "騰訊 大升", "own_text": None, "content": None, "author": "x", "like_count": 3, "reply_count": 14,
            "created_at": "2026-11-20T05:29:54.000Z", "last_reply_at": "2026-11-21T00:00:00Z", "ai_status": None}
    r = ap.normalize(item, "lihkg", "0700.HK", "Asia/Hong_Kong")
    assert r["ts"] == pd.Timestamp("2026-11-20T05:29:54Z") and r["likes"] == 3 and r["reposts"] == 14


def test_llm_reasoning_model_and_messy_model_name(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "vendor/model:free vendor/model:free")        # duplicated paste
    sent = {}
    def post(url, json=None, **k):
        sent["model"] = json["model"]
        return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, text="", json=lambda: {
            "choices": [{"finish_reason": "stop",
                         "message": {"content": None, "reasoning": "Texts [1] and [2]... final: [0.4, -0.7]"}}]})
    monkeypatch.setattr(sa.requests, "post", post)
    assert sa._llm_batch(["a", "b"], "X") == [0.4, -0.7] and sent["model"] == "vendor/model:free"


def test_llm_failure_modes_fall_back(monkeypatch, capsys):
    monkeypatch.setenv("LLM_API_KEY", "k"); monkeypatch.setenv("LLM_MODEL", "m")
    mk = lambda code, js: types.SimpleNamespace(status_code=code, text="boom", raise_for_status=lambda: None, json=lambda: js)
    monkeypatch.setattr(sa.requests, "post", lambda *a, **k: mk(429, {}))
    assert sa._llm_batch(["a"], "X") is None and "HTTP 429" in capsys.readouterr().out
    monkeypatch.setattr(sa.requests, "post", lambda *a, **k: mk(200, {"choices": [{"message": {"content": None}}]}))
    assert sa._llm_batch(["a"], "X") is None and "no usable score array" in capsys.readouterr().out
    s, m = sa.score_texts(["bullish rally"], "X")
    assert m == "lexicon" and s[0] > 0


def test_llm_post_cap_keeps_most_influential(monkeypatch):
    monkeypatch.setenv("MAX_LLM_POSTS", "45")
    n = 100
    posts = pd.DataFrame({"ts": pd.Timestamp("2026-11-20", tz="UTC"), "ticker": "A", "source": "naver",
                          "text": [f"bullish {i}" for i in range(n)], "likes": list(range(n)),
                          "reposts": 0, "views": 0, "followers": 0})
    r = sa.score_ticker(posts, pd.DataFrame(columns=exa_news.COLS), "A")
    assert r["mentions_posts"] == 100 and r["posts_scored"] == 45
    assert set(r["scored_posts"].likes) == set(range(55, 100))                 # top 45 by engagement


def test_no_llm_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setattr(sys, "argv", ["main.py", "--demo", "--no-llm"])
    main.main()
    assert "LLM_API_KEY" not in os.environ


def test_few_posts_do_not_outweigh_news():
    one = pd.DataFrame({"ts": pd.Timestamp("2026-11-20", tz="UTC"), "ticker": "A", "source": "s",
                        "text": ["bullish rally"], "likes": 0, "reposts": 0, "views": 0, "followers": 0})
    news = pd.DataFrame({"ts": pd.Timestamp("2026-11-20", tz="UTC"), "ticker": "A", "title": "t", "url": "u",
                         "text": ["crash, downgrade, sell"] * 10})
    r = sa.score_ticker(one, news, "A")
    assert r["direction"] == "Bearish"                       # 1 bullish post vs 10 bearish articles


def test_slang_lexicon():
    assert sa.lexicon_score("삼성전자 떡상 가즈아") > 0 and sa.lexicon_score("떡락 물렸다 설거지") < 0
    assert sa.lexicon_score("騰訊急升睇好") > 0 and sa.lexicon_score("恒指插水") < 0
