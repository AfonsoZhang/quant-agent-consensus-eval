"""Check the scheduled cohort's market data before starting an evaluation."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trading_eval import config, us_bars
from trading_eval.review_shadow import SESSION
from scripts.run_cohort import check_pre_open_window


def completed_session(now, spy_meta):
    """Match the bar parser's close boundary, including reported early closes."""
    close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if spy_meta.get("session_close"):
        reported = datetime.fromisoformat(spy_meta["session_close"]).astimezone(config.US_TZ)
        if reported.date() == now.date():
            close = reported
    day = now.date() if now >= close else now.date() - timedelta(days=1)
    return SESSION.rollback(day).date()


def retry_history(symbol, bars, target, now):
    # Request the whole adjusted history together. Splicing a new row onto
    # yesterday's prices would mix adjustment factors across corporate actions.
    start = datetime.combine(bars.index[0].date(), datetime.min.time(), config.US_TZ)
    ticker = us_bars.provider_ticker(symbol)
    response = requests.get(
        f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}",
        params={"period1": int(start.timestamp()), "period2": int(now.timestamp()), "interval": "1d"},
        headers=us_bars.HEADERS, timeout=(5, 20),
    )
    response.raise_for_status()
    fresh, meta = us_bars.parse_chart(response.json(), now)
    if fresh.index[-1].date() != target or not bars.index.isin(fresh.index).all():
        return None
    us_bars.write_atomic(config.BARS_DIR / f"{symbol}.csv", fresh.to_csv(date_format="%Y-%m-%d"))
    us_bars.write_atomic(config.BARS_DIR / f"{symbol}.meta.json", json.dumps(meta, ensure_ascii=False))
    return fresh, meta


def ensure_current(market, now, cohorts, *, final):
    spy, meta = market["US.SPY"]
    target = completed_session(now, meta)
    latest = spy.index[-1].date()
    frozen = (cohorts / target.isoformat() / "cohort_manifest.json").is_file()
    print(f"Expected session {target} | SPY {latest} | frozen={frozen}", flush=True)
    if latest > target:
        raise ValueError(f"Unexpected SPY session {latest} after {target}")
    if frozen:
        # Never rebuild an older scoreboard from a lagging snapshot.
        return latest == target

    stale = [s for s, (bars, _) in market.items() if bars.index[-1].date() < target]
    if stale:
        print(f"Retrying {len(stale)} lagging histories with explicit dates", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = {s: pool.submit(retry_history, s, market[s][0], target, now) for s in stale}
            for symbol, job in jobs.items():
                try:
                    result = job.result()
                except (requests.RequestException, LookupError, TypeError, ValueError) as exc:
                    print(f"{symbol} retry failed: {exc}", file=sys.stderr)
                    continue
                if result is not None:
                    market[symbol] = result

    current = {s for s, (bars, _) in market.items() if bars.index[-1].date() == target}
    equities = sum(market[s][1]["instrument_type"] == "EQUITY" for s in config.US_UNIVERSE if s in current)
    missing = [s for s in config.BENCHMARKS if s not in current]
    print(f"Session {target} | current equities={equities} | missing benchmarks={missing}")
    if missing or equities < 100:
        reason = f"Daily bars not ready for {target}: missing benchmarks={missing}, current equities={equities}"
        if final or not check_pre_open_window(target.isoformat(), now=now)[0]:
            raise RuntimeError(reason)
        print(f"::warning::{reason}. Deferring to the next scheduled run.")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Fail if the last retry still lacks current bars")
    args = parser.parse_args()
    market = us_bars.load_market([*config.US_UNIVERSE, *config.MARKET_FACTORS],
                                 refresh=True, allow_errors=True)
    ready = ensure_current(market, datetime.now(config.US_TZ), ROOT / "cohorts", final=args.final)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print(f"ready={str(ready).lower()}", file=out)


if __name__ == "__main__":
    main()
