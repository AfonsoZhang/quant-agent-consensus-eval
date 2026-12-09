"""按入场前冻结的决策评估三种门槛，记录所有候选等额预留现金的收益。"""

import argparse
import csv
import json
import math
import shutil
import tempfile
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import mean, median

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"

from pandas import Timestamp
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay

from . import config
from .data_fetch import number
from .gates import GATE_KEYS
from .us_bars import symbol_code

HORIZONS = ("T+5", "T+10", "T+20", "TB")
STRATEGIES = dict(zip(("quant", *GATE_KEYS), ("Quant-Only", "Gate A 严格", "Gate B 否决", "Gate C 仓位")))
STRATEGIES["spy"] = "SPY"
COHORT = ("mode", "backend", "model", "effort", "depth", "protocol_manifest_sha256")


class EquityHolidays(AbstractHolidayCalendar):
    """Scheduled US equity-market closures in the forward evaluation period."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SESSION = CustomBusinessDay(calendar=EquityHolidays())


@lru_cache(maxsize=512)
def next_open(asof):
    day = (Timestamp(asof) + SESSION).date()
    return datetime.combine(day, datetime.min.time(), config.US_TZ).replace(hour=9, minute=30)


def read_bars(directory, symbol):
    symbol = symbol_code(symbol)
    path = Path(directory) / f"{symbol}.csv"
    if not path.exists():
        return []
    bars = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            prices = {k: number(row[k]) for k in ("open", "high", "low", "close")}
            if all(v is not None and v > 0 for v in prices.values()):
                bars[row["date"]] = dict(date=row["date"], **prices)
    return [bars[d] for d in sorted(bars)]


def outcomes(bars, asof, spy=None):
    """与量化标签一致，固定期限按 SPY 交易日历对齐。缺价保留待定。"""
    sessions = spy if spy is not None else bars
    start = bisect_right(sessions, asof, key=lambda r: r["date"])
    forward = sessions[start : start + 61]
    result = dict(
        entry_date=None,
        entry_price=None,
        returns=dict.fromkeys(HORIZONS),
        excess=dict.fromkeys(HORIZONS),
        barrier="PENDING",
        exit_date=None,
    )
    if not forward:
        return result
    prices = {r["date"]: r for r in bars}
    entry_date = forward[0]["date"]
    result["entry_date"] = entry_date
    if entry_date not in prices:
        return result
    entry = prices[entry_date]["open"]
    result["entry_price"] = entry
    for n in (5, 10, 20):
        if len(forward) > n and forward[n]["date"] in prices:
            key = f"T+{n}"
            ret = prices[forward[n]["date"]]["open"] / entry - 1
            result["returns"][key] = ret
            if spy is not None:
                result["excess"][key] = ret - (forward[n]["open"] / forward[0]["open"] - 1)
    upper, lower = entry * 1.2, entry * 0.85
    for held, session in enumerate(forward[:60], 1):
        row = prices.get(session["date"])
        if row is None:
            break
        if row["open"] <= lower or row["open"] >= upper:
            tag, price = ("SL" if row["open"] <= lower else "TP"), row["open"]
        elif row["low"] <= lower:
            tag, price = "SL", lower
        elif row["high"] >= upper:
            tag, price = "TP", upper
        elif held == 60:
            tag, price = "TIMEOUT", row["close"]
        else:
            continue
        result.update(barrier=tag, exit_date=row["date"])
        result["returns"]["TB"] = price / entry - 1
        if spy is not None:
            result["excess"]["TB"] = price / entry - session["close"] / forward[0]["open"]
        break
    return result


def ranks(values):
    ordered = sorted(enumerate(values), key=lambda pair: pair[1])
    result = [0.0] * len(values)
    offset = 0
    for _, ties in groupby(ordered, key=lambda pair: pair[1]):
        indices = [i for i, _ in ties]
        rank = offset + (len(indices) + 1) / 2
        for i in indices:
            result[i] = rank
        offset += len(indices)
    return result


def spearman(pairs):
    if len(pairs) < 5:
        return None
    a, b = (ranks(values) for values in zip(*pairs))
    ma, mb = mean(a), mean(b)
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den if den else None


def metrics(rows, horizon, strategy):
    matured = [
        (r, result["returns"][horizon]) for r, result in rows if result["returns"][horizon] is not None
    ]
    if strategy == "spy":
        returns = [res["returns"][horizon] - res["excess"][horizon] for _, res in rows
                   if res["excess"][horizon] is not None]
        n = len(returns)
        return dict(count=n, matured=n, pending=len(rows) - n, invest_rate=1.0 if n else None,
                    win_rate=mean(v > 0 for v in returns) if n else None,
                    mean_return=mean(returns) if n else None, mean_excess=0.0 if n else None,
                    median_return=median(returns) if n else None, worst_loss=min(returns, default=None),
                    opportunity_return=mean(returns) if n else None, veto_regret=None)
    invested, rejected = [], []
    for r, ret in matured:
        size = 1.0 if strategy == "quant" else r["gates"][strategy]["size"]
        if size:
            invested.append(size * ret)
        else:
            rejected.append(ret)
    excess = [(r, res["excess"][horizon]) for r, res in rows if res["excess"][horizon] is not None]
    invested_excess = [
        ret * (1.0 if strategy == "quant" else r["gates"][strategy]["size"])
        for r, ret in excess
        if strategy == "quant" or r["gates"][strategy]["size"]
    ]
    n = len(matured)
    return dict(
        mean_excess=mean(invested_excess) if invested_excess else None,
        count=len(invested),
        matured=n,
        pending=len(rows) - n,
        invest_rate=len(invested) / n if n else None,
        win_rate=mean(v > 0 for v in invested) if invested else None,
        mean_return=mean(invested) if invested else None,
        median_return=median(invested) if invested else None,
        worst_loss=min(invested, default=None),
        opportunity_return=sum(invested) / n if n else None,
        veto_regret=mean(rejected) if rejected and strategy in GATE_KEYS else None,
    )


def review(records, bars_dir):
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r.get(f) for f in COHORT)].append(r)
    cache, summaries = {}, []
    spy = read_bars(bars_dir, "US.SPY")
    for cohort, entries in sorted(groups.items(), key=lambda item: str(item[0])):
        rows, seen = [], set()
        duplicate = late = undated = 0
        stamped = []
        for r in entries:
            stamp = datetime.fromisoformat(r["decided_at"]) if r.get("decided_at") else None
            if stamp is None or stamp.tzinfo is None:
                undated += 1
                continue
            stamped.append((stamp, r))
        for stamp, r in sorted(stamped, key=lambda item: item[0]):
            symbol = r["symbol"]
            key = (symbol, r["asof"])
            if key in seen:
                duplicate += 1
                continue
            if symbol not in cache:
                cache[symbol] = read_bars(bars_dir, symbol)
            result = outcomes(cache[symbol], r["asof"], spy)
            if stamp >= next_open(r["asof"]):
                late += 1
                continue
            seen.add(key)
            rows.append((r, result))
        scores = {}
        for k in (*config.INDICATORS, "composite_score"):
            pairs = []
            for r, result in rows:
                value = r.get("composite_score") if k == "composite_score" else r["scorecard"].get(k)
                ret = result["excess"]["T+20"]
                if value is not None and ret is not None:
                    pairs.append((value, ret))
            scores[k] = dict(n=len(pairs), rho=spearman(pairs))
        buy_rows = [(r, res) for r, res in rows if r["quant_direction"] == "BUY"]
        summaries.append(
            dict(
                cohort=dict(zip(COHORT, cohort)),
                duplicate=duplicate,
                late=late,
                undated=undated,
                n=len(rows),
                errors=sum(r.get("evaluation_status") == "error" for r, _ in rows),
                metrics={h: {s: metrics(buy_rows, h, s) for s in STRATEGIES} for h in HORIZONS},
                correlations=scores,
                outcomes=[dict(symbol=r["symbol"], asof=r["asof"], **res) for r, res in rows],
            )
        )
    return summaries


def pct(v):
    return "—" if v is None else f"{v:.2%}"


def markdown(summaries):
    lines = [
        "# 前瞻影子评估",
        "",
        "T+1 取信号日后首个有效成交日开盘价，T+5、10、20 取入场后对应交易日开盘价，与 SPY 同期对齐。"
        "三重障碍从入场当日起算，止盈 20%，止损 15%，满 60 个成交日按收盘价退出；"
        "优先检查开盘跳空，随后同日双触取止损，跳空按更不利的止损开盘价或更有利的止盈开盘价成交。",
        "",
        "门控比较只纳入量化 BUY，指标相关性覆盖所有已评标的。障碍超额收益使用退出日 SPY 收盘价近似。每个候选等额预留资金，半仓只计一半收益，空仓收益为零。胜率、均值、中位数和最差收益按已投资的成熟样本计算。"
        "平均超额按已投资仓位对比同期等仓位 SPY。每候选收益覆盖全部成熟样本，可直接比较三道门与量化基线。否决后收益为被拒股票的满仓平均收益。"
        "统计为毛收益，未计费用、滑点及组合资金约束。",
    ]
    if not summaries:
        lines += ["", "暂无影子记录。"]
    for group in summaries:
        cohort = " / ".join(str(v) for v in group["cohort"].values() if v is not None)
        lines += [
            "",
            f"## {cohort}",
            "",
            f"候选 {group['n']}，重复 {group['duplicate']}，"
            f"入场后才冻结 {group['late']}，缺少冻结时间 {group['undated']}，评审失败 {group['errors']}。",
            "",
            "|期限|策略|投资数/成熟数|待成熟|投资率|胜率|平均收益|平均超额|中位收益|最差收益|每候选收益|否决后收益|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for h, by_strategy in group["metrics"].items():
            for s, m in by_strategy.items():
                cells = [h, STRATEGIES[s], f"{m['count']}/{m['matured']}", str(m["pending"])]
                cells += [
                    pct(m[k])
                    for k in (
                        "invest_rate",
                        "win_rate",
                        "mean_return",
                        "mean_excess",
                        "median_return",
                        "worst_loss",
                        "opportunity_return",
                        "veto_regret",
                    )
                ]
                lines.append("|" + "|".join(cells) + "|")
        lines += ["", "### 指标与 T+20 超额收益的秩相关", "", "|指标|样本数|Spearman ρ|", "|---|---:|---:|"]
        for k, stat in group["correlations"].items():
            rho = "—" if stat["rho"] is None else f"{stat['rho']:.3f}"
            lines.append(f"|{config.INDICATORS.get(k, '综合分')}|{stat['n']}|{rho}|")
        lines += [
            "",
            "### 个股兑现",
            "",
            "|信号日|股票|入场日|入场价|T+5 收益/超额|T+10 收益/超额|T+20 收益/超额|三重障碍|退出日|障碍收益|",
            "|---|---|---|---:|---:|---:|---:|---|---|---:|",
        ]
        for r in group["outcomes"]:
            cells = [
                r["asof"],
                r["symbol"],
                r["entry_date"] or "待入场",
                str(r["entry_price"]) if r["entry_price"] is not None else "—",
                *(pct(r["returns"][h]) + " / " + pct(r["excess"][h]) for h in HORIZONS[:3]),
                r["barrier"],
                r["exit_date"] or "—",
                pct(r["returns"]["TB"]),
            ]
            lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow-log", type=Path, default=config.SHADOW_LOG_PATH)
    parser.add_argument("--bars-dir", type=Path, default=config.BARS_DIR)
    parser.add_argument("--out", type=Path, help="输出文件，默认打印到终端")
    args = parser.parse_args()
    summaries = []
    if args.shadow_log.exists():
        with args.shadow_log.open(encoding="utf-8") as stream:
            summaries = review((json.loads(line) for line in stream if line.strip()), args.bars_dir)
    elif args.shadow_log != config.SHADOW_LOG_PATH:
        parser.error(f"影子记录文件不存在 {args.shadow_log}")
    if args.out is None:
        print(markdown(summaries))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        mtime = args.out.stat().st_mtime_ns
        with tempfile.NamedTemporaryFile(
            prefix=f"{args.out.name}.{mtime}.", dir="/tmp", delete=False
        ) as backup:
            shutil.copy2(args.out, backup.name)
            print(f"原报告已备份 {backup.name}")
    args.out.write_text(markdown(summaries), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
