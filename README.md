# HengSeng / KRX Sentiment Price Prediction Agent

Pipeline: **ingest** (Apify social posts + Exa news + yfinance OHLCV, all UTC) → **score** (engagement/reach-weighted; multilingual keyword lexicon in the submitted run, optional LLM scoring supported) → **signal** (direction, Long/Short/Hold, support/resistance) →
**predict** t+1 (walk-forward validated) → **report** (ranked per exchange, HTML).

## Run
```bash
pip install -r requirements.txt
cp .env.example .env          # fill keys + Apify actor IDs
python main.py                # live
python main.py --use-cache    # reuse last scrape (never crashes on API limits)
python main.py --demo         # SYNTHETIC data, offline smoke test only
python main.py --check        # pre-flight: keys, yfinance, Exa, and one tiny call per Apify actor
python -m pytest              # unite tests (mocked Apify/Exa/yfinance/LLM, leakage + learning checks)
```
Recommended first run: `--check` -> fix actor inputs in `config.py` -> `python main.py` -> commit `outputs/` and `data/cache/`.
Failures never crash the run: a failed ticker is logged to `outputs/errors.json`; a missing key skips that source with a warning.
Outputs: `outputs/report.html`, `results.csv/json`, `aligned_<ticker>.csv` (daily sentiment aligned to price bars).

## Sources (Apify actors, defaults in `config.py`)
| Exchange | Source 1 | Source 2 |
|---|---|---|
| HKEX | LIHKG keyword search (`claude_code_reviewer/lihkg-scraper-en`) | Telegram public channels (`automation-lab/telegram-channel-messages-scraper`) |
| KRX | Naver stock discussion boards (`hgservices/naver-stock-discussion-scraper`) | Telegram public channels (same actor) |

Telegram has no global search, so set public channel handles in `.env` (`TELEGRAM_CHANNELS_HKEX/KRX`);
messages are matched to tickers by keyword. LIHKG search results are mostly thread titles/snippets.

## Assumptions
- "Exchange" = HKEX and KRX, 5 tickers each (`config.py`). Two social sources per exchange are supported; in the submitted run only one per exchange returned data (Telegram channels were not configured).
- Daily bars; posts are bucketed to the exchange-local calendar date (after-close posts are not rolled forward).

## Method & honest limitations
- **Coverage is uneven.** Naver is fetched newest-first with a per-stock cap (`NAVER_MAX_POSTS`, default 100). Busy
  stocks produce that many posts in hours, so Korean sentiment is effectively a snapshot of the latest hours, not a
  10-day series (see `posts_span_days` in the report). LIHKG returned very few posts per HK stock, so HK sentiment is
  mostly news-driven; post weight is shrunk by volume so a few posts cannot dominate.
- **Sentiment history is ~10 days (~7 trading bars)**, far too short to train or validate a sentiment model.
  The t+1 model therefore uses **price/volume features only**, trained on 3y of history with
  `TimeSeriesSplit(gap=1)` (no shuffling). Sentiment is applied afterwards as a transparent overlay
  (`main.make_signal`), so its predictive value is **not validated**.
- Reported OOS metrics: directional accuracy vs. majority-class baseline, RMSE vs. naive zero forecast, MAE,
  annualized Sharpe of the sign strategy (no costs/slippage). Daily-return prediction is near-random; if the model
  doesn't beat the baseline it is flagged `model_reliable=False` and down-weighted.
- `confidence` reflects data volume only, not forecast accuracy.
- Naive timestamps from scrapers are assumed to be exchange-local time (HKT/KST), epoch values are read as UTC.
- Scraper coverage varies by actor; missing follower/view counts are treated as 0 in weighting.
- Not financial advice.

## Results (live run, 2026-11-27)
Data: 516 social posts (HKEX 16 from LIHKG; KRX 500 from Naver), 100 Exa news articles (10 per ticker), yfinance daily bars.
Sentiment used a multilingual keyword lexicon (--no-llm, due to time).

Known limitations of this run:
- Telegram was not configured, so each exchange has ONE social source (LIHKG / Naver), not two.
- LIHKG returned very few posts (1-8 per ticker); HKEX sentiment is mostly news-driven.
- Naver hit the 100-post cap within hours (posts_span_days 0.0-0.4), so KRX social sentiment is a snapshot of the
  latest hours, not a 10-day series.
- The t+1 model (walk-forward, TimeSeriesSplit gap=1) does not beat the naive majority-class baseline for 9 of 10
  tickers; the one exception (3690.HK) is within noise. All tickers are flagged model_reliable=False.
- Position signals (Long/Short/Hold) blend heuristic sentiment thresholds and are not validated out of sample.
  The single Long (000660.KS) rests on a few hours of posts and should not be read as a trading signal.