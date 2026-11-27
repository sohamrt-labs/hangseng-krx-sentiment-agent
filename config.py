"""Central config. Fill actor IDs in .env after testing them in the Apify Store."""
import os
import re
from dotenv import load_dotenv

load_dotenv()

LOOKBACK_DAYS = 10
PRICE_HISTORY = "3y"          # long history for the walk-forward model
TZ = {"HKEX": "Asia/Hong_Kong", "KRX": "Asia/Seoul"}

TICKERS = {
    "HKEX": [
        {"ticker": "0700.HK", "name": "Tencent Holdings", "keywords": ["騰訊", "Tencent"]},
        {"ticker": "9988.HK", "name": "Alibaba Group", "keywords": ["阿里巴巴", "阿里"]},
        {"ticker": "3690.HK", "name": "Meituan", "keywords": ["美團", "Meituan"]},
        {"ticker": "1810.HK", "name": "Xiaomi", "keywords": ["小米", "雷軍"]},
        {"ticker": "0005.HK", "name": "HSBC Holdings", "keywords": ["滙豐", "匯豐"]},
    ],
    "KRX": [
        {"ticker": "005930.KS", "name": "Samsung Electronics", "keywords": ["삼성전자", "Samsung Electronics"]},
        {"ticker": "000660.KS", "name": "SK Hynix", "keywords": ["SK하이닉스", "SK Hynix"]},
        {"ticker": "035420.KS", "name": "NAVER", "keywords": ["네이버", "035420"]},
        {"ticker": "035720.KS", "name": "Kakao", "keywords": ["카카오", "035720"]},
        {"ticker": "005380.KS", "name": "Hyundai Motor", "keywords": ["현대차", "Hyundai Motor"]},
    ],
}

def actor_id(env_name: str, default: str) -> str:
    """Actor ID from .env if it looks valid ('user/name' or a 17-char ID), else the default."""
    v = (os.getenv(env_name) or "").strip()
    if v and not re.fullmatch(r"[\w.-]+[/~][\w.-]+|[A-Za-z0-9]{17}", v):
        print(f"[WARN] {env_name}={v!r} is not a valid actor ID -> using default {default}")
        return default
    return v or default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


def get_channels(env_name: str) -> list:
    """Comma-separated public Telegram channel handles from .env."""
    return [c.strip().lstrip("@") for c in (os.getenv(env_name) or "").split(",") if c.strip()]


# Two sources per exchange (brief requirement). Actor IDs default to the Apify Store actors checked on
# 2026-11-26; override in .env if you prefer another. `scope` says how the actor is called:
#   keyword  -> one run per ticker keyword            ({query})
#   ticker   -> one run per ticker                    ({code}, {since_date})
#   channel  -> one run per exchange over Telegram channels listed in .env; messages are then
#               matched to tickers by keyword (Telegram has no global search)
# Placeholders available everywhere: {since_date} (YYYY-MM-DD), {since_rel} (e.g. 10d).
SOURCES = {
    "HKEX": [
        {"name": "lihkg", "scope": "keyword",
         "actor": actor_id("APIFY_ACTOR_HKEX_1", "claude_code_reviewer/lihkg-scraper-en"),
         "input": {"mode": "search", "keywords": ["{query}"], "order": "desc_reply_time",
                   "dateFrom": "{since_rel}", "maxItems": 50}},
        {"name": "telegram", "scope": "channel", "channels_env": "TELEGRAM_CHANNELS_HKEX",
         "actor": actor_id("APIFY_ACTOR_HKEX_2", "automation-lab/telegram-channel-messages-scraper"),
         "input": {"channels": "{channels}", "maxMessages": 300}},
    ],
    "KRX": [
        {"name": "naver", "scope": "ticker",
         "actor": actor_id("APIFY_ACTOR_KRX_1", "hgservices/naver-stock-discussion-scraper"),
         "alt": "xXFbG2oX6UpaPtcTC",   # same actor's internal ID, used if the name lookup 404s
         "input": {"stocks": ["{code}"], "dateFrom": "{since_date}", "maxResults": _int_env("NAVER_MAX_POSTS", 100)}},
        {"name": "telegram", "scope": "channel", "channels_env": "TELEGRAM_CHANNELS_KRX",
         "actor": actor_id("APIFY_ACTOR_KRX_2", "automation-lab/telegram-channel-messages-scraper"),
         "input": {"channels": "{channels}", "maxMessages": 300}},
    ],
}
