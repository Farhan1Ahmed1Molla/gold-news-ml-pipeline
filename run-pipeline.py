import http.client
import logging
import math
import os
import random
import tempfile
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import yfinance as yf
from signals import generate_signal
from sklearn.linear_model import LinearRegression
from storage import (
    DEFAULT_CSV_PATH,
    DEFAULT_DB_PATH,
    backfill_actuals,
    migrate_csv_if_needed,
    upsert_forecast,
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

RSS_URL = (
    "https://news.google.com/rss/search?q=gold+price+market&hl=en-US&gl=US&ceid=US:en"
)
HTTP_TIMEOUT_SECONDS = 20
MAX_NEWS_RETRIES = 4
BASE_BACKOFF_SECONDS = 2.0
MAX_RETRY_DELAY_SECONDS = 60.0
MAX_JITTER_SECONDS = 1.0
NEWS_COLUMNS = ("Date", "Headline", "Sentiment")
EXCHANGE_TIMEZONE = ZoneInfo("America/New_York")
NEWS_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

logger = logging.getLogger(__name__)


def fetch_gold_prices(period: str = "5y") -> pd.DataFrame:
    """Fetch Gold Futures (GC=F) closing prices with tz-naive normalized dates."""
    gold_ticker = yf.Ticker("GC=F")
    raw_history = gold_ticker.history(period=period)
    if raw_history.empty or "Close" not in raw_history.columns:
        raise RuntimeError(
            "Insufficient Gold Futures data returned by yfinance (need >= 2 rows)."
        )

    df_gold = raw_history[["Close"]].dropna().reset_index()
    if df_gold.shape[1] < 2:
        raise RuntimeError(
            "Insufficient Gold Futures data returned by yfinance (need >= 2 rows)."
        )

    df_gold.columns = ["Date", "Gold_price"]
    df_gold["Gold_price"] = pd.to_numeric(df_gold["Gold_price"], errors="coerce")
    df_gold = df_gold[
        df_gold["Gold_price"].notna()
        & df_gold["Gold_price"].map(math.isfinite)
        & (df_gold["Gold_price"] > 0)
    ].copy()

    dates = pd.to_datetime(df_gold["Date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    df_gold["Date"] = dates.dt.normalize()
    df_gold = (
        df_gold.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    if len(df_gold) < 2:
        raise RuntimeError(
            "Insufficient Gold Futures data returned by yfinance (need >= 2 rows)."
        )
    return df_gold


def _is_retryable_http_error(exc: HTTPError) -> bool:
    """Return True for HTTP 429 rate limits and transient 5xx server errors."""
    return exc.code == 429 or 500 <= exc.code < 600


def _parse_retry_after(headers: object) -> float | None:
    """Parse Retry-After header (seconds or HTTP-date), capped at MAX_RETRY_DELAY_SECONDS."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw_value = headers.get("Retry-After")
    if raw_value is None and isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                raw_value = value
                break
    if raw_value is None:
        return None
    stripped = str(raw_value).strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            target_dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if target_dt is None:
            return None
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=timezone.utc)
        seconds = (target_dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_DELAY_SECONDS)


def _compute_retry_delay(exc: Exception, attempt: int) -> float:
    """Compute retry wait seconds from Retry-After or exponential backoff with jitter."""
    retry_after = _parse_retry_after(getattr(exc, "headers", None))
    if retry_after is not None:
        return retry_after
    base_wait = min(MAX_RETRY_DELAY_SECONDS, BASE_BACKOFF_SECONDS * (2**attempt))
    jitter = random.uniform(0.0, MAX_JITTER_SECONDS)
    return min(MAX_RETRY_DELAY_SECONDS, base_wait + jitter)


def _fetch_rss_bytes(
    rss_url: str, max_retries: int | None = None
) -> bytes | None:
    """Fetch raw RSS bytes, retrying 429/5xx/network errors and returning None if exhausted."""
    retries = MAX_NEWS_RETRIES if max_retries is None else max_retries
    if retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {retries}")

    req = Request(rss_url, headers=NEWS_REQUEST_HEADERS)
    for attempt in range(retries + 1):
        try:
            with urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as response:
                return response.read()
        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            try:
                if isinstance(exc, HTTPError) and not _is_retryable_http_error(exc):
                    raise
                error_detail = (
                    f"HTTP {exc.code} ({exc.reason})"
                    if isinstance(exc, HTTPError)
                    else f"{type(exc).__name__}: {exc}"
                )
                if attempt >= retries:
                    logger.warning(
                        "News RSS fetch failed after %d attempts (%s); "
                        "falling back to empty news DataFrame.",
                        attempt + 1,
                        error_detail,
                    )
                    return None
                delay = _compute_retry_delay(exc, attempt)
                logger.warning(
                    "Transient error fetching news RSS (%s, attempt %d/%d); "
                    "retrying in %.2fs.",
                    error_detail,
                    attempt + 1,
                    retries + 1,
                    delay,
                )
            finally:
                if getattr(exc, "fp", None) is not None:
                    exc.close()
            time.sleep(delay)
    return None


def fetch_news_sentiment(
    rss_url: str = RSS_URL, max_retries: int | None = None
) -> pd.DataFrame:
    """Fetch live Google News RSS headlines and score them with VADER."""
    raw_feed = _fetch_rss_bytes(rss_url, max_retries=max_retries)
    if raw_feed is None:
        return pd.DataFrame(columns=list(NEWS_COLUMNS))

    feed = feedparser.parse(raw_feed)
    if not feed.entries and (
        getattr(feed, "bozo", False) or not getattr(feed, "version", "")
    ):
        logger.warning(
            "News RSS payload could not be parsed (%s); falling back to empty news DataFrame.",
            getattr(feed, "bozo_exception", "unrecognized feed format"),
        )
        return pd.DataFrame(columns=list(NEWS_COLUMNS))

    analyzer = SentimentIntensityAnalyzer()
    news_list: list[dict[str, object]] = []
    for entry in feed.entries:
        pub_parsed = getattr(entry, "published_parsed", None)
        title = getattr(entry, "title", "")
        if pub_parsed is None or not isinstance(title, str) or not title.strip():
            continue
        try:
            pub_dt_utc = datetime(*pub_parsed[:6], tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        pub_date = pub_dt_utc.astimezone(EXCHANGE_TIMEZONE).strftime("%Y-%m-%d")
        score = analyzer.polarity_scores(title)["compound"]
        news_list.append({"Date": pub_date, "Headline": title, "Sentiment": score})

    return pd.DataFrame(news_list, columns=list(NEWS_COLUMNS))


def update_csv_log(
    new_log_row: pd.DataFrame, csv_path: str | Path = DEFAULT_CSV_PATH
) -> None:
    """Update forecast_log.csv idempotently without duplicating the same Date."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    today_date_str = str(new_log_row["Date"].iloc[0]).strip()

    existing_log = pd.DataFrame()
    if target.exists() and target.stat().st_size > 0:
        try:
            existing_log = pd.read_csv(target)
        except pd.errors.EmptyDataError:
            existing_log = pd.DataFrame()

    if not existing_log.empty and "Date" in existing_log.columns:
        existing_log = existing_log.copy()
        existing_dates = existing_log["Date"].astype(str).str.strip()
        existing_log["Date"] = existing_dates
        existing_log = existing_log[existing_dates != today_date_str]
        updated_log = pd.concat([existing_log, new_log_row], ignore_index=True)
    else:
        updated_log = new_log_row.copy()

    updated_log["Date"] = updated_log["Date"].astype(str).str.strip()
    updated_log = updated_log.sort_values("Date").reset_index(drop=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.stem}_", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        updated_log.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main(
    db_path: str | Path = DEFAULT_DB_PATH,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> dict[str, object]:
    """Run daily gold price + news sentiment pipeline and persist V1 CSV + V2 SQLite."""
    # 1. Fetch 5 years of historical Gold Futures data
    df_gold = fetch_gold_prices()

    # 2. Fetch live Gold news from Google News RSS
    df_news = fetch_news_sentiment()

    # 3. Aggregate news by date and merge with Gold prices
    if not df_news.empty:
        df_news["Date"] = pd.to_datetime(df_news["Date"]).dt.normalize()
        daily_sentiment = (
            df_news.groupby("Date")
            .agg(
                Avg_Sentiment=("Sentiment", "mean"),
                Article_Count=("Headline", "count"),
            )
            .reset_index()
        )
        df_merged = pd.merge(df_gold, daily_sentiment, on="Date", how="left")
    else:
        df_merged = df_gold.copy()
        df_merged["Avg_Sentiment"] = 0.0
        df_merged["Article_Count"] = 0

    df_merged["Avg_Sentiment"] = df_merged["Avg_Sentiment"].fillna(0.0)
    df_merged["Article_Count"] = df_merged["Article_Count"].fillna(0)

    # 4. Create target column (Tomorrow's Price) and split historical vs. live row
    df_merged["Tommorow_Price"] = df_merged["Gold_price"].shift(-1)

    historical_data = df_merged.dropna(subset=["Tommorow_Price"])
    today_row = df_merged.tail(1)

    clean_features = ["Gold_price", "Avg_Sentiment"]
    X_clean = historical_data[clean_features]
    y = historical_data["Tommorow_Price"]
    test_X_clean = today_row[clean_features]

    # 5. Train de-biased Linear Regression model and predict tomorrow's price
    clean_model = LinearRegression()
    clean_model.fit(X_clean, y)

    today_price = float(today_row["Gold_price"].values[0])
    if not math.isfinite(today_price) or today_price <= 0:
        raise ValueError(f"Invalid today gold price: {today_price}")

    clean_pred = float(clean_model.predict(test_X_clean)[0])
    if not math.isfinite(clean_pred) or clean_pred <= 0:
        raise ValueError(
            f"Model predicted non-positive or non-finite price ({clean_pred}); cannot proceed."
        )
    clean_move = clean_pred - today_price
    predicted_change_pct = (clean_move / today_price) * 100.0
    today_date_str = pd.to_datetime(today_row["Date"].values[0]).strftime("%Y-%m-%d")

    article_count = int(today_row["Article_Count"].values[0])
    sentiment_score = (
        0.0 if article_count == 0 else float(today_row["Avg_Sentiment"].values[0])
    )

    signal = generate_signal(predicted_change_pct, sentiment_score, article_count)

    # 6. Persist V2 record to SQLite (migrate CSV -> backfill prior row -> upsert today)
    migrated_count = migrate_csv_if_needed(csv_path, db_path)
    backfilled_count = backfill_actuals(today_date_str, today_price, db_path)
    record: dict[str, object] = {
        "run_date": today_date_str,
        "current_price": today_price,
        "predicted_price": clean_pred,
        "predicted_change_pct": predicted_change_pct,
        "sentiment_score": sentiment_score,
        "article_count": article_count,
        "signal": signal,
    }
    upsert_forecast(record, db_path)

    # 7. Build today's 1-row forecast log and update forecast_log.csv idempotently
    new_log_row = pd.DataFrame(
        {
            "Date": [today_date_str],
            "Today_Gold_Price": [round(today_price, 2)],
            "Avg_Sentiment": [round(sentiment_score, 4)],
            "Article_Count": [article_count],
            "Predicted_Tomorrow_Price": [round(clean_pred, 2)],
            "Expected_Move_USD": [round(clean_move, 2)],
        }
    )
    update_csv_log(new_log_row, csv_path)

    print(
        f"Daily pipeline completed! Signal={signal} "
        f"(pred_change={predicted_change_pct:+.3f}%, "
        f"migrated={migrated_count}, backfilled={backfilled_count})"
    )
    print(new_log_row)
    return {
        **record,
        "migrated": migrated_count,
        "backfilled": backfilled_count,
    }


if __name__ == "__main__":
    main()
