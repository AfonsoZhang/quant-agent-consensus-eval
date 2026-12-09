"""按 SEC 实际申报日重建 TTM。收入、盈利和每股收益按期间累加，稀释股数按期间加权平均。"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"

from . import config as c
from .data_fetch import cik_lookup, number, sec_get
from .us_bars import provider_ticker, symbol_code, write_atomic

CACHE = c.CACHE_DIR / "pit_gaap"
TAGS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "Revenue",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "operating_income": ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities"),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "diluted_eps": ("EarningsPerShareDiluted", "DilutedEarningsLossPerShare"),
    "shares_diluted": (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "AdjustedWeightedAverageShares",
        "CommonStockSharesOutstanding",
    ),
}
RATIOS = ["pit_rev_yoy", "pit_op_margin", "pit_op_margin_chg", "pit_net_margin"]
PIT_FEATURES = [*RATIOS, "pit_ep", "pit_sp", "pit_days_since_filing"]


def _events(company):
    events = defaultdict(list)
    facts = company.get("facts", {})
    for metric, tags in TAGS.items():
        for priority, tag in enumerate(tags):
            for namespace in ("us-gaap", "ifrs-full", "dei"):
                units = facts.get(namespace, {}).get(tag, {}).get("units", {})
                for unit, entries in units.items():
                    if metric == "shares_diluted" and unit != "shares":
                        continue
                    if metric == "diluted_eps" and not unit.endswith("/shares"):
                        continue
                    if metric in ("revenue", "operating_income", "net_income") and not (
                        len(unit) == 3 and unit.isalpha() and unit.isupper()
                    ):
                        continue
                    for entry in entries:
                        val = number(entry.get("val"))
                        if val is None:
                            continue
                        try:
                            filed = date.fromisoformat(entry["filed"])
                            end = date.fromisoformat(entry["end"])
                            start = date.fromisoformat(entry.get("start", entry["end"]))
                        except (KeyError, TypeError, ValueError):
                            continue
                        days = (end - start).days + 1
                        if end <= filed and (
                            70 <= days <= 385 or (days == 1 and tag == "CommonStockSharesOutstanding")
                        ):
                            events[filed].append((metric, unit, start, end, priority, val))
    return events


def _ttm(periods, cutoff, shares=False):
    """每个截止日只拼接连续且不重叠的季度。年度/前三季差额补财年第四季。"""
    quarters, annuals, ytd, instant = {}, {}, {}, {}
    for (start, end), (_, value) in periods.items():
        if end > cutoff or end < cutoff - timedelta(days=780):
            continue
        days = (end - start).days + 1
        if 70 <= days <= 105:
            quarters[end] = (start, value)
        elif 345 <= days <= 385:
            annuals[end] = (start, value)
        elif 245 <= days <= 295:
            ytd[start] = (end, value)
        elif days == 1:
            instant[end] = value
    for end, (start, annual) in annuals.items():
        if end in quarters:
            continue
        stub = ytd.get(start)
        if not stub:
            first = sorted((e, s, v) for e, (s, v) in quarters.items() if start <= s and e < end)
            if (
                len(first) == 3
                and first[0][1] == start
                and all(first[i][1] == first[i - 1][0] + timedelta(days=1) for i in (1, 2))
            ):
                total = sum(v * ((e - s).days + 1 if shares else 1) for e, s, v in first)
                stub = first[-1][0], total / ((first[-1][0] - start).days + 1) if shares else total
        if stub:
            prev, value = stub
            days = (end - prev).days
            if 70 <= days <= 105:
                q4 = (
                    (annual * ((end - start).days + 1) - value * ((prev - start).days + 1)) / days
                    if shares
                    else annual - value
                )
                quarters[end] = (prev + timedelta(days=1), q4)
    candidates = {end: v for end, (_, v) in annuals.items()}
    # 取最新完整年度或连续四季。有四个季度时优先使用季度数据。
    for end in sorted(quarters, reverse=True):
        if candidates and end < max(candidates):
            break
        last, total, span = end, 0.0, 0
        for _ in range(4):
            if last not in quarters:
                break
            start, value = quarters[last]
            days = (last - start).days + 1
            span += days
            total += value * (days if shares else 1)
            last = start - timedelta(days=1)
        else:
            if 340 <= span <= 400:
                candidates[end] = total / span if shares else total
                break
    if candidates:
        end = max(candidates)
        if shares and instant and max(instant) > end:
            return max(instant), instant[max(instant)]
        return end, candidates[end]
    if shares and instant:
        end = max(instant)
        return end, instant[end]
    return None, np.nan


def reconstruct(company):
    events = _events(company)
    known = defaultdict(dict)
    rows = []
    for filed in sorted(events):
        # 同一申报日/期间只选最高优先级标签。保存新增与修订的原始期间值，便于核对 TTM。
        selected = {}
        for metric, unit, start, end, priority, val in sorted(events[filed], key=lambda e: -e[4]):
            selected[metric, unit, start, end] = (priority, val)
        changes = []
        for (metric, unit, start, end), fact in selected.items():
            periods = known[metric, unit]
            if (start, end) not in periods or periods[start, end][1] != fact[1]:
                changes.append(dict(metric=metric, unit=unit, start=str(start), end=str(end), value=fact[1]))
                periods[start, end] = fact
        if not changes:
            continue
        raw_row = dict(filed=filed, period_facts=json.dumps(changes, separators=(",", ":")))

        def latest(metric, cutoff, unit=None):
            options = []
            for (m, u), periods in known.items():
                if m != metric or (unit and u != unit):
                    continue
                end, value = _ttm(periods, cutoff, metric == "shares_diluted")
                if end:
                    options.append((end, u == "USD", u, value))
            return max(options, default=(None, False, unit, np.nan))

        end, _, currency, rev = latest("revenue", filed)
        eps_end, _, eps_unit, eps_value = latest("diluted_eps", filed)
        if end is None and eps_end is None:
            rows.append(raw_row)
            continue
        if end is None:
            end, currency = eps_end, eps_unit.split("/")[0]

        def matching(metric, target, unit):
            e, _, _, value = latest(metric, target, unit)
            return value if e == target else np.nan

        op = matching("operating_income", end, currency)
        net = matching("net_income", end, currency)
        eps = eps_value if eps_unit == currency + "/shares" else np.nan
        shares = matching("shares_diluted", end, "shares")
        # 财年采用 52/53 周或自然年，按期末而非 SEC 申报日找同比基期。
        prior_end, _, _, prev = latest("revenue", end - timedelta(days=345), currency)
        if not prior_end or (end - prior_end).days > 385:
            prev = np.nan
        prev_op = matching("operating_income", prior_end, currency) if prev > 0 else np.nan
        margin = np.clip(op / rev, -2, 1) if rev > 0 else np.nan
        rows.append(
            dict(
                **raw_row,
                end=end,
                eps_end=eps_end,
                currency=currency,
                revenue=rev,
                operating_income=op,
                net_income=net,
                diluted_eps=eps,
                shares_diluted=shares,
                pit_rev_yoy=np.clip(rev / prev - 1, -1, 5) if prev > 0 else np.nan,
                pit_op_margin=margin,
                pit_net_margin=np.clip(net / rev, -2, 1) if rev > 0 else np.nan,
                pit_op_margin_chg=np.clip(margin - np.clip(prev_op / prev, -2, 1), -1, 1)
                if prev > 0
                else np.nan,
                pit_ttm_eps=eps if currency == "USD" else np.nan,
                pit_ttm_rev_per_share=rev / shares if shares > 0 and currency == "USD" else np.nan,
            )
        )
    return pd.DataFrame(rows).reindex(
        columns=[
            "filed",
            "end",
            "eps_end",
            "currency",
            *TAGS,
            *RATIOS,
            "pit_ttm_eps",
            "pit_ttm_rev_per_share",
            "period_facts",
        ]
    )


def read_cache(symbol, directory=CACHE):
    path = Path(directory) / (symbol_code(symbol) + ".csv")
    try:
        frame = pd.read_csv(path, parse_dates=["filed", "end"])
        if not {*RATIOS, "pit_ttm_eps", "pit_ttm_rev_per_share"} <= set(frame):
            raise ValueError("SEC 缓存列缺失")
        frame["filed"] = pd.to_datetime(frame.filed, errors="raise")
        return frame
    except FileNotFoundError:
        return pd.DataFrame()
    except (OSError, ValueError) as exc:
        print(f"{symbol} SEC 缓存读取失败: {exc}", file=sys.stderr)
        return pd.DataFrame()


def update(symbol, refresh=False, directory=CACHE):
    path = Path(directory) / (symbol_code(symbol) + ".csv")
    if not refresh and path.exists() and time.time() - path.stat().st_mtime < 30 * 86400:
        cached = read_cache(symbol, directory)
        if not cached.empty:
            return cached
    cik = cik_lookup(provider_ticker(symbol))
    facts = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").json()
    frame = reconstruct(facts)
    if not frame.empty:
        write_atomic(path, frame.to_csv(index=False))
    return frame


def align_pit_daily(bars_df, pit_df):
    trade_dates = pd.DatetimeIndex(pd.to_datetime(bars_df.get("date", bars_df.index)))
    days = pd.DataFrame({"date": trade_dates, "raw_close": bars_df.raw_close.to_numpy()})
    if pit_df.empty:
        return pd.DataFrame(np.nan, index=bars_df.index, columns=PIT_FEATURES)
    facts = pit_df.drop(columns="period_facts", errors="ignore").sort_values("filed").copy()
    if "end" in facts:
        facts = facts.dropna(subset=["end"])
        # 非财报申报可能只重复旧数或变更时点股数，不能重置最近有效财报日期。
        fields = facts.drop(columns="filed")
        prev = fields.shift()
        facts = facts.loc[~(fields.eq(prev) | (fields.isna() & prev.isna())).all(axis=1)]
    if facts.empty:
        return pd.DataFrame(np.nan, index=bars_df.index, columns=PIT_FEATURES)
    facts["filed"] = pd.to_datetime(facts.filed)
    aligned = pd.merge_asof(
        days.sort_values("date"),
        facts.sort_values("filed"),
        left_on="date",
        right_on="filed",
        direction="backward",
        allow_exact_matches=False,
    ).set_index("date")
    price = aligned.raw_close.where(aligned.raw_close > 0)
    aligned["pit_ep"] = (aligned.pit_ttm_eps / price).clip(-0.5, 0.5)
    aligned["pit_sp"] = (aligned.pit_ttm_rev_per_share / price).clip(0, 5)
    aligned["pit_days_since_filing"] = (aligned.index - aligned.filed).dt.days.clip(0, 365)
    return aligned[PIT_FEATURES].reindex(trade_dates).set_axis(bars_df.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--symbols", nargs="+")
    args = parser.parse_args()
    symbols = (
        [symbol_code(s) for arg in args.symbols for s in arg.split(",")] if args.symbols else c.US_UNIVERSE
    )

    def build(symbol):
        try:
            frame = update(symbol, args.refresh)
            print(symbol, len(frame), flush=True)
            return not frame.empty and frame.end.notna().any()
        except (requests.RequestException, OSError, ValueError, LookupError) as exc:
            print(symbol, exc, file=sys.stderr)
            return False

    with ThreadPoolExecutor(max_workers=3) as pool:
        covered = sum(pool.map(build, symbols))
    print(f"SEC PIT {covered}/{len(symbols)}")
