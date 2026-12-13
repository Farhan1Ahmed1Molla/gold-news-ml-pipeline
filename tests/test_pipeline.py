"""Offline end-to-end unit tests for run-pipeline.py."""

import csv
import importlib.util
import logging
from email.message import Message
from pathlib import Path
from types import ModuleType
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

from storage import get_forecast, list_forecasts

_PIPELINE_PATH = Path(__file__).resolve().parent.parent / "run-pipeline.py"


def _load_pipeline_module() -> ModuleType:
    """Import run-pipeline.py by file path since its filename contains a hyphen."""
    spec = importlib.util.spec_from_file_location("run_pipeline", _PIPELINE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_gold_df() -> pd.DataFrame:
    """Create deterministic tz-naive Gold Futures test prices."""
    dates = pd.date_range("2026-11-20", periods=6, freq="B")
    prices = [3600.0, 3610.0, 3620.0, 3630.0, 3640.0, 3650.0]
    return pd.DataFrame({"Date": dates, "Gold_price": prices})


def test_pipeline_migrates_backfills_upserts_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full V2 run migrates V1 CSV, backfills prior row, upserts today, and handles re-runs."""
    pipeline = _load_pipeline_module()
    db_file = tmp_path / "gold.db"
    csv_file = tmp_path / "forecast_log.csv"

    with csv_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Date",
                "Today_Gold_Price",
                "Avg_Sentiment",
                "Article_Count",
                "Predicted_Tomorrow_Price",
                "Expected_Move_USD",
            ]
        )
        writer.writerow(["2026-11-26", "3640.0", "0.10", "12", "3645.0", "5.0"])

    monkeypatch.setattr(pipeline, "fetch_gold_prices", _sample_gold_df)
    monkeypatch.setattr(
        pipeline,
        "fetch_news_sentiment",
        lambda: pd.DataFrame(
            [
                {"Date": "2026-11-27", "Headline": "Gold rallies", "Sentiment": 0.4},
                {"Date": "2026-11-27", "Headline": "Strong demand", "Sentiment": 0.2},
            ]
        ),
    )

    first = pipeline.main(db_path=db_file, csv_path=csv_file)
    assert first["run_date"] == "2026-11-27"
    assert first["migrated"] == 1
    assert first["backfilled"] == 1
    assert first["article_count"] == 2
    assert first["sentiment_score"] == pytest.approx(0.3)

    prior = get_forecast("2026-11-26", db_file)
    assert prior is not None
    assert prior["actual_next_price"] == pytest.approx(3650.0)
    assert prior["abs_error"] == pytest.approx(5.0)

    # Same-day re-run must not duplicate DB rows or CSV rows
    second = pipeline.main(db_path=db_file, csv_path=csv_file)
    assert second["migrated"] == 0
    assert second["backfilled"] == 0
    assert len(list_forecasts(db_file)) == 2

    df_csv = pd.read_csv(csv_file)
    assert list(df_csv["Date"]) == ["2026-11-26", "2026-11-27"]


def test_pipeline_empty_news_forces_zero_sentiment_and_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty RSS feed results in article_count == 0, sentiment_score == 0.0, and HOLD."""
    pipeline = _load_pipeline_module()
    db_file = tmp_path / "empty_news.db"
    csv_file = tmp_path / "empty_news.csv"

    monkeypatch.setattr(pipeline, "fetch_gold_prices", _sample_gold_df)
    monkeypatch.setattr(pipeline, "fetch_news_sentiment", lambda: pd.DataFrame())

    result = pipeline.main(db_path=db_file, csv_path=csv_file)
    assert result["article_count"] == 0
    assert result["sentiment_score"] == 0.0
    assert result["signal"] == "HOLD"


_SAMPLE_RSS_XML = b"""<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0">
  <channel>
    <title>Gold News</title>
    <item>
      <title>Gold rallies strongly on safe-haven demand</title>
      <pubDate>Fri, 27 Nov 2026 12:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Central banks continue steady gold accumulation</title>
      <pubDate>Fri, 27 Nov 2026 15:30:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_http_error(code: int, retry_after: str | None = None) -> HTTPError:
    """Construct an HTTPError with optional Retry-After header."""
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError(
        url="https://news.google.com/rss/test",
        code=code,
        msg="Too Many Requests" if code == 429 else "HTTP Error",
        hdrs=headers,
        fp=None,
    )


def test_fetch_news_sentiment_sets_realistic_headers_and_parses_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request sends realistic User-Agent and Accept headers instead of urllib default."""
    pipeline = _load_pipeline_module()
    captured_requests: list[object] = []

    def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured_requests.append(req)
        return _FakeHTTPResponse(_SAMPLE_RSS_XML)

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen)

    df = pipeline.fetch_news_sentiment()
    assert len(captured_requests) == 1
    req = captured_requests[0]
    user_agent = req.get_header("User-agent")
    accept = req.get_header("Accept")
    assert user_agent is not None and "urllib" not in user_agent.lower()
    assert accept is not None and "xml" in accept.lower()
    assert list(df.columns) == ["Date", "Headline", "Sentiment"]
    assert len(df) == 2


def test_fetch_news_sentiment_retries_429_with_exponential_backoff_and_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 429 retries with exponential backoff + jitter and succeeds when feed recovers."""
    pipeline = _load_pipeline_module()
    attempts = 0
    sleep_calls: list[float] = []

    def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _make_http_error(429)
        return _FakeHTTPResponse(_SAMPLE_RSS_XML)

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen)
    monkeypatch.setattr(pipeline.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(pipeline.random, "uniform", lambda _a, _b: 0.25)

    df = pipeline.fetch_news_sentiment(max_retries=4)
    assert attempts == 3
    assert sleep_calls == [pytest.approx(2.25), pytest.approx(4.25)]
    assert len(df) == 2


def test_fetch_news_sentiment_respects_and_caps_retry_after_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry-After header overrides backoff, is capped at 60s, and invalid values fall back."""
    pipeline = _load_pipeline_module()
    responses: list[HTTPError | _FakeHTTPResponse] = [
        _make_http_error(429, retry_after="5"),
        _make_http_error(429, retry_after="180"),
        _make_http_error(429, retry_after="not-a-delay"),
        _FakeHTTPResponse(_SAMPLE_RSS_XML),
    ]
    sleep_calls: list[float] = []

    def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        outcome = responses.pop(0)
        if isinstance(outcome, HTTPError):
            raise outcome
        return outcome

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen)
    monkeypatch.setattr(pipeline.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(pipeline.random, "uniform", lambda _a, _b: 0.5)

    df = pipeline.fetch_news_sentiment(max_retries=4)
    assert sleep_calls == [pytest.approx(5.0), pytest.approx(60.0), pytest.approx(8.5)]
    assert len(df) == 2


def test_fetch_news_sentiment_retries_5xx_and_raises_on_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient 5xx errors retry, whereas non-retryable 404 errors fail immediately."""
    pipeline = _load_pipeline_module()
    sleep_calls: list[float] = []
    monkeypatch.setattr(pipeline.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(pipeline.random, "uniform", lambda _a, _b: 0.0)

    attempts = 0

    def fake_urlopen_503(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _make_http_error(503)
        return _FakeHTTPResponse(_SAMPLE_RSS_XML)

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen_503)
    df = pipeline.fetch_news_sentiment(max_retries=2)
    assert attempts == 2
    assert sleep_calls == [pytest.approx(2.0)]
    assert len(df) == 2

    sleep_calls.clear()
    calls_404 = 0

    def fake_urlopen_404(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal calls_404
        calls_404 += 1
        raise _make_http_error(404)

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen_404)
    with pytest.raises(HTTPError) as exc_info:
        pipeline.fetch_news_sentiment(max_retries=2)
    assert exc_info.value.code == 404
    assert calls_404 == 1
    assert sleep_calls == []


def test_fetch_news_sentiment_429_exhausted_falls_back_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Exhausted 429 retries log a warning and return an empty schema-valid DataFrame."""
    pipeline = _load_pipeline_module()
    attempts = 0
    sleep_calls: list[float] = []

    def always_429(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        raise _make_http_error(429)

    monkeypatch.setattr(pipeline, "urlopen", always_429)
    monkeypatch.setattr(pipeline.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(pipeline.random, "uniform", lambda _a, _b: 0.0)

    with caplog.at_level(logging.WARNING):
        df = pipeline.fetch_news_sentiment(max_retries=3)

    assert attempts == 4
    assert len(sleep_calls) == 3
    assert df.empty
    assert list(df.columns) == ["Date", "Headline", "Sentiment"]
    assert any("429" in rec.message for rec in caplog.records)

    # Verify downstream main() completes cleanly when live RSS keeps returning 429
    monkeypatch.setattr(pipeline, "fetch_gold_prices", _sample_gold_df)
    monkeypatch.setattr(pipeline, "MAX_NEWS_RETRIES", 1)
    result = pipeline.main(
        db_path=tmp_path / "fallback_429.db",
        csv_path=tmp_path / "fallback_429.csv",
    )
    assert result["article_count"] == 0
    assert result["sentiment_score"] == 0.0
    assert result["signal"] == "HOLD"


def test_fetch_gold_prices_handles_empty_duplicates_and_bad_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty yfinance data raises RuntimeError; duplicate/non-positive prices are cleaned."""
    pipeline = _load_pipeline_module()

    class _FakeTicker:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def history(self, period: str = "5y") -> pd.DataFrame:
            return self._df

    monkeypatch.setattr(pipeline.yf, "Ticker", lambda _sym: _FakeTicker(pd.DataFrame()))
    with pytest.raises(RuntimeError, match="Insufficient Gold Futures"):
        pipeline.fetch_gold_prices()

    # Duplicate normalized dates keep the latest row; <=0 / NaN / inf prices are dropped
    idx = pd.to_datetime(
        [
            "2026-11-24 10:00",
            "2026-11-24 16:00",
            "2026-11-25 16:00",
            "2026-11-26 16:00",
            "2026-11-27 16:00",
        ]
    ).tz_localize("America/New_York")
    raw_df = pd.DataFrame(
        {"Close": [3590.0, 3605.0, -10.0, float("inf"), 3620.0]},
        index=idx,
    )
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda _sym: _FakeTicker(raw_df))
    cleaned = pipeline.fetch_gold_prices()
    assert len(cleaned) == 2
    assert list(cleaned["Gold_price"]) == [3605.0, 3620.0]
    assert cleaned["Date"].dt.tz is None


def test_fetch_news_sentiment_retries_network_errors_and_warns_on_bozo_feed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """URLError/TimeoutError retry and fall back; HTML/malformed 200 payload logs warning."""
    pipeline = _load_pipeline_module()
    sleep_calls: list[float] = []
    monkeypatch.setattr(pipeline.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(pipeline.random, "uniform", lambda _a, _b: 0.0)

    attempts = 0

    def flaky_network(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise URLError("DNS temporary failure")
        if attempts == 2:
            raise TimeoutError("read timed out")
        return _FakeHTTPResponse(_SAMPLE_RSS_XML)

    monkeypatch.setattr(pipeline, "urlopen", flaky_network)
    df = pipeline.fetch_news_sentiment(max_retries=3)
    assert attempts == 3
    assert sleep_calls == [pytest.approx(2.0), pytest.approx(4.0)]
    assert len(df) == 2

    # Exhausted network errors fall back gracefully
    sleep_calls.clear()
    monkeypatch.setattr(
        pipeline,
        "urlopen",
        lambda req, timeout=0.0: (_ for _ in ()).throw(URLError("offline")),
    )
    with caplog.at_level(logging.WARNING):
        empty_df = pipeline.fetch_news_sentiment(max_retries=1)
    assert empty_df.empty
    assert list(empty_df.columns) == ["Date", "Headline", "Sentiment"]
    assert any("URLError" in rec.message for rec in caplog.records)

    # 200 OK HTML/malformed payload logs bozo warning and returns empty schema-valid DF
    caplog.clear()
    monkeypatch.setattr(
        pipeline,
        "urlopen",
        lambda req, timeout=0.0: _FakeHTTPResponse(b"<html><body>Blocked</body></html>"),
    )
    with caplog.at_level(logging.WARNING):
        bozo_df = pipeline.fetch_news_sentiment(max_retries=0)
    assert bozo_df.empty
    assert list(bozo_df.columns) == ["Date", "Headline", "Sentiment"]
    assert any("could not be parsed" in rec.message for rec in caplog.records)


def test_fetch_news_sentiment_converts_utc_pubdate_to_ny_trading_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late-evening US news (early next UTC day) maps to the NY trading date."""
    pipeline = _load_pipeline_module()
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Gold steady after US market close</title>
          <pubDate>Sat, 28 Nov 2026 02:30:00 GMT</pubDate>
        </item>
      </channel>
    </rss>
    """
    monkeypatch.setattr(
        pipeline,
        "urlopen",
        lambda req, timeout=0.0: _FakeHTTPResponse(rss_xml),
    )

    df = pipeline.fetch_news_sentiment()
    assert list(df["Date"]) == ["2026-11-27"]


def test_update_csv_log_creates_parent_handles_empty_file_and_dedups_whitespace(
    tmp_path: Path,
) -> None:
    """update_csv_log creates parent dirs, handles whitespace-only CSV, and strips Date."""
    pipeline = _load_pipeline_module()
    nested_csv = tmp_path / "nested" / "dir" / "forecast_log.csv"

    row1 = pd.DataFrame(
        {
            "Date": ["2026-11-26"],
            "Today_Gold_Price": [3640.0],
            "Avg_Sentiment": [0.1],
            "Article_Count": [5],
            "Predicted_Tomorrow_Price": [3645.0],
            "Expected_Move_USD": [5.0],
        }
    )
    pipeline.update_csv_log(row1, nested_csv)
    assert nested_csv.exists()

    # Overwrite with whitespace/BOM-only file to verify EmptyDataError guard
    bom_csv = tmp_path / "bom_only.csv"
    bom_csv.write_text("\ufeff   \n", encoding="utf-8")
    pipeline.update_csv_log(row1, bom_csv)
    assert list(pd.read_csv(bom_csv)["Date"]) == ["2026-11-26"]

    # Padded existing Date is deduplicated cleanly and leaves no .tmp artifacts
    padded_csv = tmp_path / "padded.csv"
    padded_csv.write_text(
        "Date,Today_Gold_Price,Avg_Sentiment,Article_Count,Predicted_Tomorrow_Price,Expected_Move_USD\n"
        " 2026-11-26 ,3630.0,0.0,1,3631.0,1.0\n",
        encoding="utf-8",
    )
    pipeline.update_csv_log(row1, padded_csv)
    df_out = pd.read_csv(padded_csv)
    assert len(df_out) == 1
    assert df_out["Today_Gold_Price"].iloc[0] == pytest.approx(3640.0)
    assert not list(padded_csv.parent.glob("*.tmp"))
