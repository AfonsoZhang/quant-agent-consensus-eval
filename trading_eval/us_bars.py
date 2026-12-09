"""获取美股复权日线，只保留已收盘的交易日。"""

import argparse
import json
import os
import re
import sys
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"
from . import config as c

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; US-Equity-Research/1.0)"}


def symbol_code(value):
    value = value.strip().upper()
    if value not in c.MACRO_TICKERS and not re.fullmatch(r"US\.[A-Z][A-Z0-9.-]{0,14}", value):
        raise ValueError(f"无效美股代码 {value!r}")
    return value


def provider_ticker(symbol):
    symbol = symbol_code(symbol)
    if symbol == "US.MMC":
        return "MRSH"
    return c.MACRO_TICKERS.get(symbol, symbol[3:].replace(".", "-"))


def symbols_arg(value):
    return [symbol_code(s) for s in value.split(",") if s.strip()]


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(content)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def parse_chart(payload, now=None):
    result = payload["chart"]["result"][0]
    meta = result["meta"]
    now = now or datetime.now(c.US_TZ)
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert(c.US_TZ)
        .normalize()
        .tz_localize(None)
    )
    q = pd.DataFrame(result["indicators"]["quote"][0], index=dates, dtype=float)
    if "volume" not in q:
        q["volume"] = np.nan
    q["raw_close"] = q["close"]
    adj = result["indicators"].get("adjclose")
    adjusted = pd.Series(adj[0]["adjclose"], index=dates, dtype=float) if adj else q.close
    # 无有效复权值时保留当日原始价格，不跨日填充因子。
    valid = (adjusted > 0) & np.isfinite(adjusted) & (q.raw_close > 0) & np.isfinite(q.raw_close)
    factor = (adjusted / q.raw_close).where(valid, 1.0)
    q["close"] = adjusted.where(valid, q.raw_close)
    for col in ("open", "high", "low"):
        q[col] *= factor
    q = q.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])
    q = q[(q[["open", "high", "low", "close"]] > 0).all(axis=1)]
    q = q.loc[q.volume.isna() | q.volume.ge(0)]
    regular = meta.get("currentTradingPeriod", {}).get("regular", {})
    close_time = datetime.fromtimestamp(regular["end"], c.US_TZ) if regular.get("end") else None
    completed = now >= close_time if close_time and close_time.date() == now.date() else now.hour >= 16
    last_date = now.date() if completed else now.date() - timedelta(days=1)
    q = q.loc[q.index <= pd.Timestamp(last_date)].sort_index()
    q = q.loc[~q.index.duplicated(keep="last"), ["open", "high", "low", "close", "raw_close", "volume"]]
    if q.empty:
        raise ValueError("没有已收盘的有效日线")
    q.index.name = "date"
    return q, dict(
        instrument_type=meta["instrumentType"],
        short_name=meta.get("shortName") or meta.get("longName"),
        exchange=meta.get("exchangeName"),
        currency=meta.get("currency"),
        fetched_at=now.isoformat(),
        session_close=close_time.isoformat() if close_time else None,
    )


def cached_bars(symbol, directory=c.BARS_DIR):
    directory = Path(directory)
    stem = symbol_code(symbol)
    q = pd.read_csv(directory / f"{stem}.csv", parse_dates=["date"], index_col="date")
    meta = json.loads((directory / f"{stem}.meta.json").read_text())
    return q.sort_index(), meta


def get_bars(symbol, refresh=False, directory=c.BARS_DIR):
    symbol = symbol_code(symbol)
    now = datetime.now(c.US_TZ)
    try:
        q, meta = cached_bars(symbol, directory)
        fetched = datetime.fromisoformat(meta["fetched_at"])
        close_time = datetime.fromisoformat(meta["session_close"]) if meta.get("session_close") else None
        if close_time is None or close_time.date() != now.date():
            close_time = now.replace(hour=16, minute=0, second=0, microsecond=0)
        if not refresh and fetched.date() == now.date() and not (fetched < close_time <= now):
            return q, meta
    except (FileNotFoundError, ValueError, KeyError):
        pass
    error = None
    ticker = provider_ticker(symbol)
    for attempt, host in enumerate(("query1", "query2", "query1")):
        if attempt:
            time.sleep(1.5 * attempt)
        try:
            r = requests.get(
                f"https://{host}.finance.yahoo.com/v8/finance/chart/{ticker}",
                params={"range": "10y", "interval": "1d"},
                headers=HEADERS,
                timeout=(5, 20),
            )
            r.raise_for_status()
            q, meta = parse_chart(r.json(), now)
            write_atomic(Path(directory) / f"{symbol}.csv", q.to_csv(date_format="%Y-%m-%d"))
            write_atomic(Path(directory) / f"{symbol}.meta.json", json.dumps(meta, ensure_ascii=False))
            return q, meta
        except (requests.RequestException, LookupError, TypeError, ValueError) as exc:
            error = exc
            if isinstance(exc, requests.HTTPError) and exc.response.status_code in (400, 404):
                break
    raise RuntimeError(f"{symbol} 日线获取失败: {error}")


def load_market(symbols, refresh=False, allow_errors=False, cached_only=False):
    symbols = list(dict.fromkeys(symbols))
    market = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {s: pool.submit(cached_bars, s) if cached_only else pool.submit(get_bars, s, refresh) for s in symbols}
        for symbol, job in jobs.items():
            try:
                market[symbol] = job.result()
            except (RuntimeError, ValueError, OSError) as exc:
                if not allow_errors:
                    raise
                print(f"{symbol}: {exc}", file=sys.stderr)
    if allow_errors:
        n = sum(meta["instrument_type"] == "EQUITY" for s, (_, meta) in market.items() if s in c.US_UNIVERSE)
        if n < 100 or any(s not in market for s in c.BENCHMARKS):
            raise RuntimeError(f"需要 SPY、QQQ 和至少 100 只有效股票，当前 {n} 只")
    return market


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--symbols", type=symbols_arg, default=None)
    args = parser.parse_args()
    symbols = args.symbols or [*c.US_UNIVERSE, *c.MARKET_FACTORS]
    for symbol, (bars, meta) in load_market(symbols, args.refresh, allow_errors=args.symbols is None).items():
        print(symbol, len(bars), bars.index[-1].date(), meta["instrument_type"])
