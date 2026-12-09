"""次新股的当期同业估值、上市事件窗口及短周期观察。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import sys
from threading import Lock
import time

import numpy as np
import pandas as pd
import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"

from . import config as c
from . import data_fetch as data
from .us_bars import cached_bars, provider_ticker, symbols_arg, write_atomic

PEER_CACHE = c.CACHE_DIR / "peer_valuation.json"
PEER_LOCK = Lock()
PEER_MODULES = "financialData,defaultKeyStatistics,summaryDetail,assetProfile"
METRICS = (
    "revenueGrowth",
    "grossMargins",
    "operatingMargins",
    "rule_of_40",
    "forwardPE",
    "enterpriseToRevenue",
)
MULTIPLES = {"enterpriseToRevenue": "ev_sales", "forwardPE": "forward_pe"}
WINDOWS = {"quiet": (15, 35), "pre_lockup": (100, 125), "post_lockup": (125, 145)}
AUX = "短周期辅助参考（样本不足，未经长周期回测验证）"
CAVEAT = "首根缓存日线作为上市代理，可能包含分拆或直接上市。样本量有限，当前成分股存在幸存者偏差。"


def metrics(fin):
    values = {k: data.number(fin.get(k)) for k in METRICS}
    g, m = values["revenueGrowth"], values["operatingMargins"]
    if g is not None and m is not None:
        values["rule_of_40"] = (g + m) * 100
    return values


def load_history(directory, asof):
    history = {}
    for symbol in (*c.BENCHMARKS, *c.US_UNIVERSE):
        try:
            bars, meta = cached_bars(symbol, directory)
        except (OSError, KeyError, ValueError):
            continue
        bars = bars.loc[:asof]
        if not bars.empty and (symbol in c.BENCHMARKS or meta["instrument_type"] == "EQUITY"):
            history[symbol] = bars
    return history


def peer_table(symbols, path=PEER_CACHE):
    def fetch(symbol):
        try:
            summary = data.quote_summary(provider_ticker(symbol), modules=PEER_MODULES)
            rows = data.quote_rows(summary, "")["financials"]
            return symbol, metrics(rows[0]) if rows else {}
        except (requests.RequestException, ValueError, LookupError, TypeError) as exc:
            print(f"{symbol} Yahoo 同业数据缺失: {exc}", file=sys.stderr)
            return symbol, {}

    with PEER_LOCK:
        try:
            cached = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            cached = {}
        fresh = time.time() - cached.get("fetched_epoch", 0) < 86400
        table = cached.get("peers", {}) if fresh else {}
        missing = [s for s in symbols if s not in table]
        if missing:
            with ThreadPoolExecutor(max_workers=3) as pool:
                for symbol, values in pool.map(fetch, missing):
                    if any(v is not None for v in values.values()):
                        table[symbol] = values
            if table:
                stamp = cached["fetched_epoch"] if fresh else time.time()
                write_atomic(path, json.dumps(dict(fetched_epoch=stamp, peers=table), allow_nan=False))
        return {s: table[s] for s in symbols if s in table}


def regression(peers, target, multiple):
    key = MULTIPLES[multiple]
    cols = ["revenueGrowth", "operatingMargins", multiple]
    frame = peers.reindex(columns=cols).dropna()
    frame = frame.loc[frame[multiple] > 0].copy()
    actual = target[multiple]
    result = {
        "implied_" + key: None,
        "actual_" + key: actual if actual and actual > 0 else None,
        key + "_premium_pct": None,
        "n_peers": len(frame),
        "r2": None,
        "coefficients": None,
        "extrapolated": None,
        "note": None,
    }
    if len(frame) < 4:
        result["note"] = "有效同业不足四家"
        return result
    # 同业的对数倍数和解释变量按列缩尾；新股保留实测值，并标明外推。
    frame[multiple] = np.log(frame[multiple])
    lo, hi = frame.quantile(0.02), frame.quantile(0.98)
    frame = frame.clip(lo, hi, axis=1)
    x = np.column_stack([np.ones(len(frame)), frame[cols[:2]]])
    y = frame[multiple].to_numpy()
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < 3:
        result["note"] = "同业解释变量共线"
        return result
    result["coefficients"] = dict(zip(("intercept", *cols[:2]), map(float, beta)))
    total = np.sum((y - y.mean()) ** 2)
    result["r2"] = float(1 - np.sum((y - x @ beta) ** 2) / total) if total > 0 else None
    if any(target[k] is None for k in cols[:2]):
        result["note"] = "新股增长率或营业利润率缺失"
        return result
    z = [target[k] for k in cols[:2]]
    result["extrapolated"] = any(not lo[k] <= target[k] <= hi[k] for k in cols[:2])
    if result["extrapolated"]:
        result["note"] = "新股解释变量超出同业缩尾范围，隐含倍数和溢折价依赖外推。"

    implied = data.number(np.exp(np.r_[1.0, z] @ beta))
    result["implied_" + key] = implied if implied and implied > 0 else None
    if result["actual_" + key] is None:
        result["note"] = "实际倍数缺失或非正"
    elif implied and implied > 0:
        result[key + "_premium_pct"] = (actual / implied - 1) * 100
    else:
        result["note"] = "隐含倍数无法估计"
    return result


def benchmark(symbol, target, peers):
    target = metrics(target)
    sector = c.SECTOR_ETF_MAP.get(symbol)
    same = {s: r for s, r in peers.items() if sector and c.SECTOR_ETF_MAP.get(s) == sector}
    pools = {"all": peers}
    if len(same) >= 8:
        pools["sector"] = same
    out = {}
    for group, pool in pools.items():
        frame = pd.DataFrame.from_dict({s: metrics(r) for s, r in pool.items()}, orient="index").reindex(
            columns=METRICS
        )
        ranks = {}
        for key in METRICS:
            v = target[key]
            vals = frame[key].dropna()
            if key in MULTIPLES:
                vals = vals[vals > 0]
            valid = v is not None and (key not in MULTIPLES or v > 0)
            pct = (
                100 * ((vals < v).sum() + 0.5 * (vals == v).sum()) / len(vals)
                if valid and len(vals)
                else None
            )
            ranks[key] = dict(
                value=v if valid else None,
                percentile=pct,
                n=len(vals),
                note=None if pct is not None else "新股或同业数据缺失 / 估值倍数非正",
            )
        out[group] = dict(
            n_peers=len(pool),
            percentiles=ranks,
            regressions={key: regression(frame, target, key) for key in MULTIPLES},
        )
    return dict(
        sector_etf=sector,
        n_same_sector=len(same),
        groups=out,
        method="增长率与营业利润率解释对数倍数。同业按 2%/98% 缩尾，新股采用实际值，超范围预测标注外推。",
    )


def event_window(ipo, asof, low, high, target=None):
    start, end = ipo + timedelta(days=low), ipo + timedelta(days=high)
    status = "UPCOMING" if asof < start else "IN_WINDOW" if asof <= end else "PASSED"
    return dict(
        start=str(start),
        end=str(end),
        status=status,
        days_remaining=max(0, ((start if asof < start else end) - asof).days),
        target=str(ipo + timedelta(days=target)) if target else None,
        days_to_target=max(0, (ipo + timedelta(days=target) - asof).days) if target else None,
    )


def calendar(bars, asof, filings, earnings):
    ipo = bars.index[0].date()
    prospectus = [
        r
        for r in filings or []
        if r["form"].split("/")[0] in ("424B4", "S-1")
        and -365 <= (date.fromisoformat(r["date"]) - ipo).days <= 30
    ]
    ref = min(prospectus, key=lambda r: abs((date.fromisoformat(r["date"]) - ipo).days), default=None)
    return dict(
        ipo_date=str(ipo),
        sec_crosscheck={k: ref[k] for k in ("form", "date")} if ref else None,
        trading_days_since_ipo=len(bars),
        calendar_days_since_ipo=(asof - ipo).days,
        quiet_period=event_window(ipo, asof, 25, 40),
        lockup=event_window(ipo, asof, 165, 195, 180),
        post_ipo_earnings_filings=sum(
            r["form"] in ("10-Q", "10-K") and str(ipo) < r["date"] <= str(asof) for r in filings
        )
        if filings is not None
        else None,
        next_earnings=next(
            (r["next_earnings"] for r in earnings if r.get("next_earnings", "") >= str(asof)), None
        ),
        note="首日计为第一个交易日；静默期和解禁按通用日历估算，实际条款以招股书为准。",
    )


def historical_study(history):
    spy = history.get("US.SPY")
    values = {k: [] for k in WINDOWS}
    names = []
    if spy is not None and not spy.empty:
        for symbol, b in history.items():
            if (
                symbol not in c.US_UNIVERSE
                or len(b) < 160
                or b.index[0] < spy.index[0] + pd.Timedelta(days=30)
            ):
                continue
            names.append(symbol)
            for window, (a, z) in WINDOWS.items():
                # 第 1 根日线是上市日；基准必须有完全相同的起止交易日。
                first, last = b.index[[a - 1, z - 1]]
                if first in spy.index and last in spy.index:
                    values[window].append(
                        float(
                            b.at[last, "close"] / b.at[first, "close"]
                            - spy.at[last, "close"] / spy.at[first, "close"]
                        )
                    )
    return dict(
        n_historical_ipos=len(names),
        symbols=names,
        caveat=CAVEAT,
        windows={
            k: dict(
                n=len(v),
                median=float(np.median(v)) if v else None,
                mean=float(np.mean(v)) if v else None,
                win_rate=float(np.mean(np.asarray(v) > 0)) if v else None,
                worst=min(v, default=None),
            )
            for k, v in values.items()
        },
    )


def short_context(b, qqq):
    close = b.close.iloc[-1]
    result = dict(
        label=AUX,
        return_day1_open=close / b.open.iloc[0] - 1,
        return_day1_close=close / b.close.iloc[0] - 1,
        drawdown=close / b.high.max() - 1,
        volume_ratio_5d=None,
    )
    if len(b) >= 5 and b.volume.median() > 0:
        result["volume_ratio_5d"] = data.number(b.volume.tail(5).mean() / b.volume.median())
    for n in (5, 10):
        excess = None
        if len(b) > n and qqq is not None:
            first, last = b.index[[-n - 1, -1]]
            if first in qqq.index and last in qqq.index:
                excess = data.number(
                    close / b.at[first, "close"] - qqq.at[last, "close"] / qqq.at[first, "close"]
                )
        result[f"excess_qqq_{n}d"] = excess
    return result


def evaluate_ipo(symbol, bars, asof, financials, filings, earnings, *, live=True, directory=c.BARS_DIR):
    bars = bars.loc[:asof]
    history = load_history(directory, asof)
    peers = [
        s for s, b in history.items() if s in c.US_UNIVERSE and s != symbol and len(b) >= c.MIN_MATURE_BARS
    ]
    pool = peer_table(peers) if live and peers else {}
    return dict(
        valuation=benchmark(symbol, financials, pool),
        calendar=calendar(bars, date.fromisoformat(asof), filings, earnings),
        historical_study=historical_study(history),
        short_horizon=short_context(bars, history.get("US.QQQ")),
    )


def evidence_rows(analysis, stamp):
    def fmt(x, spec=".1f"):
        return format(x, spec) if x is not None else "缺失"

    rows = []

    def add(topic, title):
        rows.append(dict(topic=topic, title=title, date=stamp))

    formats = {
        "revenueGrowth": ("营收增速", ".1%"),
        "grossMargins": ("毛利率", ".1%"),
        "operatingMargins": ("营业利润率", ".1%"),
        "rule_of_40": ("Rule of 40（百分点）", ".1f"),
        "forwardPE": ("预期市盈率", ".1f"),
        "enterpriseToRevenue": ("EV/Sales", ".1f"),
    }
    valuation = analysis["valuation"]
    for group, result in valuation["groups"].items():
        label = "全池" if group == "all" else valuation["sector_etf"]
        ranks = result["percentiles"]
        add(
            "valuation",
            f"{label}同业 {result['n_peers']} 家。指标 / 百分位："
            + "，".join(
                f"{formats[name][0]} {fmt(r['value'], formats[name][1])} / {fmt(r['percentile'], '.0f')}"
                for name, r in ranks.items()
            ),
        )
        for key, reg in result["regressions"].items():
            name = MULTIPLES[key]
            add(
                "regression",
                f"{label} {key} 实际 {fmt(reg['actual_' + name])} 倍，"
                f"同业隐含 {fmt(reg['implied_' + name], '.4g')} 倍，溢价 {fmt(reg[name + '_premium_pct'])}%，"
                f"n={reg['n_peers']}，R²={fmt(reg['r2'], '.2f')}。" + (reg["note"] or ""),
            )
    cal = analysis["calendar"]
    quiet, lock = cal["quiet_period"], cal["lockup"]
    add(
        "calendar",
        f"上市 {cal['ipo_date']}，至信号日 {cal['trading_days_since_ipo']} 根日线。"
        f"静默期 {quiet['start']} 至 {quiet['end']}（{quiet['status']}）；"
        f"解禁窗口 {lock['start']} 至 {lock['end']}（{lock['status']}），180 日目标 {lock['target']}。"
        f"上市后 10-Q/K {fmt(cal['post_ipo_earnings_filings'], 'd')} 份，预计财报 {cal['next_earnings'] or '缺失'}。"
        + cal["note"],
    )
    study = analysis["historical_study"]
    window_names = {"quiet": "静默期", "pre_lockup": "解禁前", "post_lockup": "解禁后"}
    add(
        "study",
        "历史超额收益（样本数 / 中位 / 均值 / 胜率 / 最差）："
        + "；".join(
            f"{window_names[k]} {v['n']} / "
            + " / ".join(fmt(v[col], ".1%") for col in ("median", "mean", "win_rate", "worst"))
            for k, v in study["windows"].items()
        )
        + "。"
        + study["caveat"],
    )
    aux = analysis["short_horizon"]
    add(
        "auxiliary",
        f"{AUX}。相对首日开盘 {fmt(aux['return_day1_open'], '.1%')}、"
        f"首日收盘 {fmt(aux['return_day1_close'], '.1%')}，高点回撤 {fmt(aux['drawdown'], '.1%')}，"
        f"相对 QQQ 五日 / 十日 {fmt(aux['excess_qqq_5d'], '.1%')} / {fmt(aux['excess_qqq_10d'], '.1%')}，"
        f"五日量 / 上市以来中位量 {fmt(aux['volume_ratio_5d'], '.2f')}。",
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", type=symbols_arg, required=True)
    args = parser.parse_args()
    spy, _ = cached_bars("US.SPY")
    asof = str(spy.index[-1].date())
    results = {}
    for symbol in args.symbols:
        packet = data.fetch_packet(dict(symbol=symbol), asof)
        if not packet.get("ipo_analysis"):
            parser.exit(1, f"{symbol}: 缺少次新诊断，{packet['source_status'].get('ipo')}\n")
        results[symbol] = packet["ipo_analysis"]
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
