"""美股 LightGBM 排序、滚动样本外评估与最新收盘信号。"""

import argparse
import inspect
import json
import math
import os
import socket
import shutil
import tempfile
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"
from . import config as c
from .pit_fundamentals import PIT_FEATURES, align_pit_daily, read_cache
from .gates import us_order_fees
from .us_bars import load_market, symbols_arg, write_atomic

RET_WINDOWS = (5, 10, 20, 60, 120)
MACRO_FEATURES = ["vix_level", "vix_chg_20d", "vix_z60", "tnx_level", "tnx_chg_20d",
                  "tnx_chg_60d", "dxy_chg_20d"]
SECTOR_FEATURES = ["rel_sector_20d", "rel_sector_60d", "sector_rel_spy_20d"]
RANK_FIELDS = ("pit_rev_yoy", "pit_op_margin", "pit_ep", "pit_sp", "ret_20d", "ret_60d", "vol_20d", "dd_60d", "rel_spy_20d")
FEATURES = [
    *(f"ret_{n}d" for n in RET_WINDOWS),
    "rel_spy_5d",
    "rel_spy_20d",
    "rel_spy_60d",
    "rel_qqq_20d",
    "ma20_gap",
    "ma60_gap",
    "dd_20d",
    "dd_60d",
    "dd_120d",
    "dist_252d_high",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "vol_ratio_10_60",
    "log_dollar_vol_20d",
    "amihud_20d",
    "vol_surge_5_20",
    *MACRO_FEATURES, *SECTOR_FEATURES, *PIT_FEATURES,
    *("cs_rank_" + f for f in RANK_FIELDS),
]


def optional_number(x):
    try:
        val = float(x)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def opend_summary(frame, funds, market="US"):
    positions = {}
    values = []
    for row in frame.itertuples():
        if not row.code.startswith("US.") or row.qty == 0:
            continue
        qty = optional_number(row.qty)
        price = optional_number(row.nominal_price)
        values.append(qty * price if qty is not None and price is not None else None)
        positions[row.code] = dict(
            held_qty=qty, cost_price=optional_number(row.cost_price), pl_ratio=optional_number(row.pl_ratio)
        )
    # cash 是按账户币种展示的汇总值。只取美金现金子项。
    usd = optional_number(funds.iloc[0].get(f"{market.lower()}_cash")) if funds is not None and len(funds) == 1 else None
    equity = math.fsum(values) if None not in values else None
    return dict(
        positions=positions,
        account=c.account_summary(dict(cash_usd=usd, position_value_usd=equity, source="opend")),
    )


def opend_positions(env):
    # SDK 初始化与查询放入有硬超时的子进程，避免断开的 OpenD 阻塞 auto 路径。
    import logging.handlers
    from unittest.mock import patch

    # SDK 导入时强制打开用户目录的轮转日志。只读查询子进程不需要 SDK 文件日志。
    with patch.object(logging.handlers, "TimedRotatingFileHandler", return_value=logging.NullHandler()):
        import futu as ft
    ctx = ft.OpenSecTradeContext(
        filter_trdmarket=ft.TrdMarket.US,
        host=os.getenv("FUTU_OPEND_HOST", "127.0.0.1"),
        port=int(os.getenv("FUTU_OPEND_PORT", "11111")),
        security_firm=ft.SecurityFirm.FUTUSECURITIES,
    )
    try:
        status, frame = ctx.position_list_query(trd_env=getattr(ft.TrdEnv, env))
        if status != ft.RET_OK:
            raise RuntimeError("OpenD 持仓查询失败")
        status, funds = ctx.accinfo_query(trd_env=getattr(ft.TrdEnv, env), refresh_cache=True)
        return opend_summary(frame, funds if status == ft.RET_OK else None)
    finally:
        ctx.close()


def read_opend(env):
    with socket.create_connection(
        (os.getenv("FUTU_OPEND_HOST", "127.0.0.1"), int(os.getenv("FUTU_OPEND_PORT", "11111"))), timeout=2
    ):
        pass
    proc = subprocess.run(
        [sys.executable, __file__, "--read-positions", env],
        capture_output=True,
        text=True,
        timeout=18,
        check=True,
    )
    line = next(s for s in reversed(proc.stdout.splitlines()) if s.startswith("POSITIONS="))
    return json.loads(line.removeprefix("POSITIONS="))


def load_portfolio(source, held=(), watch=(), env="REAL", watchlist=c.WATCHLIST, cash_usd=None):
    account = None
    rows = {}
    sources = []

    def add(symbol, role, **details):
        row = rows.setdefault(
            symbol, dict(is_held=False, is_watched=False, held_qty=None, cost_price=None, pl_ratio=None)
        )
        row[role] = True
        row.update(details)

    if source == "watchlist" and watchlist is None:
        raise ValueError("A holdings file is required with --holdings-source watchlist")
    if source in ("auto", "watchlist") and watchlist is not None:
        for r in json.loads(watchlist.read_text())["symbols"]:
            if r["code"].startswith("US.") and r["role"] in ("held", "watch"):
                add(r["code"], "is_held" if r["role"] == "held" else "is_watched")
        sources.append("watchlist")
    if source in ("auto", "opend"):
        try:
            snapshot = read_opend(env)
            account = snapshot["account"]
            for s, info in snapshot["positions"].items():
                add(s, "is_held", **info)
            sources.append("opend-" + env)
        except (OSError, subprocess.SubprocessError, ValueError, StopIteration) as exc:
            if source == "opend":
                raise RuntimeError("OpenD 持仓查询失败") from exc
            sources.append("opend-unavailable")
            print("OpenD 未返回持仓，使用观察清单与显式代码。", file=sys.stderr)
    for s in held:
        add(s, "is_held")
    for s in watch:
        add(s, "is_watched")
    if held or watch:
        sources.append("explicit")
    return rows, sources, c.account_summary(account, cash_usd)


def holdings(source, held=(), watch=(), env="REAL", watchlist=c.WATCHLIST):
    rows, sources, _ = load_portfolio(source, held, watch, env, watchlist)
    return rows, sources


def macro_features(market, dates):
    def close(symbol):
        if symbol not in market:
            return pd.Series(np.nan, index=dates)
        return market[symbol][0].close.reindex(dates)

    vix, tnx, dxy = (close(s) for s in c.MACRO_TICKERS)
    return pd.DataFrame(
        dict(
            vix_level=vix,
            vix_chg_20d=vix.pct_change(20, fill_method=None),
            vix_z60=(vix - vix.rolling(60).mean()) / vix.rolling(60).std(),
            tnx_level=tnx,
            tnx_chg_20d=tnx.diff(20),
            tnx_chg_60d=tnx.diff(60),
            dxy_chg_20d=dxy.pct_change(20, fill_method=None),
        ),
        index=dates,
    )


def build_panel(market, pit_history=None):
    spy, qqq = (market[s][0] for s in c.BENCHMARKS)
    dates = spy.index
    macro = macro_features(market, dates)
    parts = []
    for symbol, (bars, meta) in market.items():
        if symbol in c.MARKET_FACTORS or meta["instrument_type"] != "EQUITY":
            continue
        b = bars.reindex(dates)
        close = b.close
        ret = close.pct_change(fill_method=None)
        f = pd.DataFrame(index=dates)
        f["symbol"] = symbol
        f["bar_count"] = close.notna().cumsum()
        for n in RET_WINDOWS:
            f[f"ret_{n}d"] = close.pct_change(n, fill_method=None)
        for n in (5, 20, 60):
            f[f"rel_spy_{n}d"] = f[f"ret_{n}d"] - spy.close.pct_change(n, fill_method=None)
        f["rel_qqq_20d"] = f.ret_20d - qqq.close.reindex(dates).pct_change(20, fill_method=None)
        for n in (20, 60):
            f[f"ma{n}_gap"] = close / close.rolling(n).mean() - 1
        for n in (20, 60, 120):
            f[f"dd_{n}d"] = close / close.rolling(n).max() - 1
        f["dist_252d_high"] = close / b.high.rolling(252).max() - 1
        for n in (10, 20, 60):
            f[f"vol_{n}d"] = ret.rolling(n, min_periods=n - 1).std() * np.sqrt(252)
        f["vol_ratio_10_60"] = f.vol_10d / f.vol_60d
        dollars = (b.raw_close * b.volume).where(b.volume > 0)
        f["log_dollar_vol_20d"] = np.log(dollars.rolling(20).mean())
        f["amihud_20d"] = (ret.abs() / dollars).rolling(20).mean()
        f["vol_surge_5_20"] = b.volume.rolling(5).mean() / b.volume.rolling(20).mean()
        sector_symbol = c.SECTOR_ETF_MAP.get(symbol, "US.SPY")
        sector = (
            market[sector_symbol][0].close.reindex(dates)
            if sector_symbol in market
            else pd.Series(np.nan, index=dates)
        )
        for n in (20, 60):
            f[f"rel_sector_{n}d"] = f[f"ret_{n}d"] - sector.pct_change(n, fill_method=None)
        f["sector_rel_spy_20d"] = f.rel_spy_20d - f.rel_sector_20d
        pit = read_cache(symbol) if pit_history is None else pit_history.get(symbol, pd.DataFrame())
        f = f.join(macro).join(align_pit_daily(b, pit))
        exit_offset = 1 + c.HORIZON_DAYS
        f["y_excess"] = b.open.shift(-exit_offset) / b.open.shift(-1) - spy.open.shift(
            -exit_offset
        ) / spy.open.shift(-1)
        f["label_end_date"] = dates.to_series().shift(-exit_offset)
        parts.append(f[(f.bar_count >= c.MIN_MATURE_BARS) & f.ma60_gap.notna() & f.vol_60d.notna()])
    panel = pd.concat(parts).replace([np.inf, -np.inf], np.nan).sort_index(kind="stable")
    for key in RANK_FIELDS:
        panel["cs_rank_" + key] = panel.groupby(level=0)[key].rank(pct=True)
    return panel


def purged_train(panel, dates, start):
    position = dates.get_loc(start)
    cutoff = dates[max(0, position - c.PURGE_GAP_DAYS)]
    return panel[(panel.index < cutoff) & (panel.label_end_date < start) & panel.y_excess.notna()]


def training_target(rows):
    g = rows.groupby(level=0).y_excess
    lo, hi = (g.quantile(p).reindex(rows.index) for p in (0.01, 0.99))
    winsor = rows.y_excess.clip(lo, hi)
    return winsor - winsor.groupby(level=0).transform("mean")


def validation_rank_ic(rows):
    """预计算同日截面的标签秩；常数预测对当日排序没有贡献，按零计。"""
    groups = pd.factorize(rows.index)[0]
    sizes = np.bincount(groups)
    center = (sizes + 1) / 2

    def centered_ranks(values):
        ranks = pd.Series(np.asarray(values)).groupby(groups, sort=False).rank().to_numpy()
        return ranks - center[groups]

    truth = centered_ranks(rows.y_excess)
    truth_ss = np.bincount(groups, weights=truth**2)

    def metric(y_true, y_pred):
        # 使用验证日而非信号日选容量。先解决同叶碰撞，再比较已达标模型的排序能力。
        unique = pd.Series(y_pred).groupby(groups, sort=False).nunique().to_numpy()
        resolution = float((unique / sizes).min())
        if resolution <= c.V1_UNIQUE_SCORE_RATIO:
            # 所有未达标轮次的值均低于 Spearman 相关系数的下限 -1。
            return "resolution_then_rank_ic", resolution - 2.0, True
        pred = centered_ranks(y_pred)
        norm = np.sqrt(truth_ss * np.bincount(groups, weights=pred**2))
        cross = np.bincount(groups, weights=truth * pred)
        daily = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)
        return (
            "resolution_then_rank_ic",
            float(daily[truth_ss > 0].mean()) if (truth_ss > 0).any() else 0.0,
            True,
        )

    return metric


def fit_model(train, calendar, params=None):
    days = train.index.unique().sort_values()
    if len(days) < 2:
        raise ValueError("已成熟的训练日期不足")
    split = days[int(len(days) * (1 - c.INNER_VAL_RATIO))]
    inner = purged_train(train, calendar, split)
    val = train.loc[split:]
    if inner.empty or val.empty:
        raise ValueError("已成熟数据不足，无法构造隔离的内部验证集")
    params = {**c.LGBM_PARAMS, **(params or {})}
    model = lgb.LGBMRegressor(**{**params, "metric": "None"})
    # 按逐日排序能力选树数。验证标签已通过外层和内层的到期日检查。
    validation_y = val.y_excess
    if "eval_X" in inspect.signature(model.fit).parameters:
        validation = {"eval_X": val[FEATURES], "eval_y": validation_y}
    else:
        validation = {"eval_set": [(val[FEATURES], validation_y)]}
    model.fit(
        inner[FEATURES],
        training_target(inner),
        **validation,
        eval_metric=validation_rank_ic(val),
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    params["n_estimators"] = model.best_iteration_
    return lgb.LGBMRegressor(**params).fit(train[FEATURES], training_target(train))


def walk_forward(panel, calendar, min_train=c.MIN_TRAIN_DAYS, step=c.STEP_DAYS, params=None):
    scored, folds = [], []
    days = panel.index.unique().sort_values()
    for i in range(min_train + c.PURGE_GAP_DAYS, len(days), step):
        start = days[i]
        train = purged_train(panel, calendar, start)
        test = panel.loc[start : days[min(i + step, len(days)) - 1]].copy()
        model = fit_model(train, calendar, params)
        test["pred_score"] = model.predict(test[FEATURES])
        scored.append(test)
        folds.append(
            dict(
                start=str(start.date()),
                train_end=str(train.index.max().date()),
                label_end=str(train.label_end_date.max().date()),
                trees=model.n_estimators,
            )
        )
    if not scored:
        raise ValueError("历史不足，无法构建样本外窗口")
    return pd.concat(scored), folds


def regime_frame(panel, market):
    spy, qqq = (market[s][0].close for s in c.BENCHMARKS)
    regime = pd.DataFrame(
        dict(
            spy_above_ma60=spy >= spy.rolling(60).mean(),
            qqq_above_ma60=qqq >= qqq.rolling(60).mean(),
            universe_vol_20d=panel.groupby(level=0).vol_20d.mean(),
        )
    )
    scale = (c.TARGET_VOL / regime.universe_vol_20d).clip(upper=1.0)
    regime["target_exposure"] = scale * np.where(regime.spy_above_ma60, 1.0, 0.5)
    return regime


def rank_scores(rows, k):
    ranked = rows.sort_values(["pred_score", "symbol"], ascending=[False, True]).copy()
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["vol_filter_pass"] = ranked.vol_20d <= ranked.vol_20d.quantile(0.8)
    ranked["quant_direction"] = "NEUTRAL"
    bottom = ranked["rank"] > len(ranked) - int(np.floor(len(ranked) * 0.2))
    ranked.loc[bottom | (~ranked.vol_filter_pass & (ranked.pred_score < 0)), "quant_direction"] = "SELL"
    winners = ranked.loc[ranked.vol_filter_pass, "symbol"].head(k)
    ranked.loc[ranked.symbol.isin(winners), "quant_direction"] = "BUY"
    return ranked


def generate_signal(
    panel, market, tracked, sources, asof, k=c.TOP_K, params=None, training_panel=None, account=None
):
    calendar = market["US.SPY"][0].index
    asof = calendar[calendar <= pd.Timestamp(asof)][-1]
    training = panel if training_panel is None else training_panel
    train = purged_train(training, calendar, asof)
    model = fit_model(train, calendar, params)
    today = panel.loc[panel.index == asof].copy()
    if today.empty:
        raise ValueError("信号日没有可评分股票")
    today["pred_score"] = model.predict(today[FEATURES])
    ranked = rank_scores(today, k).set_index("symbol")
    records = {}
    for symbol, (bars, meta) in market.items():
        if symbol in c.MARKET_FACTORS and symbol not in tracked:
            continue
        hist = bars.loc[:asof]
        status = (
            "SCORED"
            if symbol in ranked.index
            else "ETF_OUT_OF_EQUITY_MODEL"
            if meta["instrument_type"] == "ETF"
            else "YOUNG_IPO_TRACK"
            if 0 < len(hist) < c.MIN_MATURE_BARS and meta["instrument_type"] == "EQUITY"
            else "MISSING_FEATURE_DATA"
        )
        row = dict(
            symbol=symbol,
            name=meta["short_name"],
            instrument_type=meta["instrument_type"],
            history_bars=len(hist),
            quant_status=status,
            quant_direction="IPO_TRACK" if status == "YOUNG_IPO_TRACK" else "HOLD_REVIEW",
            rank=None,
            pred_score=None,
            vol_20d=None,
            dd_60d=None,
            vol_filter_pass=None,
            is_held=False,
            is_watched=False,
            held_qty=None,
            cost_price=None,
            pl_ratio=None,
        )
        row.update(tracked.get(symbol, {}))
        if status == "SCORED":
            r = ranked.loc[symbol]
            row.update(
                rank=int(r["rank"]),
                pred_score=float(r.pred_score),
                quant_direction=r.quant_direction,
                vol_20d=float(r.vol_20d),
                dd_60d=float(r.dd_60d),
                vol_filter_pass=bool(r.vol_filter_pass),
            )
        records[symbol] = row
    regime = regime_frame(panel, market).loc[asof].to_dict()
    return dict(
        asof=str(asof.date()),
        top_k=k,
        model_diagnostics=model_diagnostics(model, train, ranked, records),
        young_ipos=[r for r in records.values() if r["quant_status"] == "YOUNG_IPO_TRACK"],
        regime=regime,
        holdings_sources=sources,
        account=c.account_summary(account),
        eligible_scores=[records[s] for s in ranked.index],
        candidates=[records[s] for s in ranked.index if records[s]["quant_direction"] == "BUY"],
        holdings_summary=[records[s] for s in tracked],
    )


def model_diagnostics(model, train, ranked, records):
    gains = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=FEATURES)
    total = gains.sum()
    categories = {"量价": 0.0, "SEC点时基本面": 0.0, "宏观与行业": 0.0}
    for feature, gain in gains.items():
        if feature.removeprefix("cs_rank_").startswith("pit_"):
            category = "SEC点时基本面"
        elif feature in MACRO_FEATURES + SECTOR_FEATURES:
            category = "宏观与行业"
        else:
            category = "量价"
        categories[category] += float(gain / total) if total else 0.0
    unique = ranked.pred_score.nunique()
    return dict(
        n_scored_mature=len(ranked),
        n_young_ipo=sum(r["quant_status"] == "YOUNG_IPO_TRACK" for r in records.values()),
        train_rows=len(train),
        num_trees=model.booster_.num_trees(),
        unique_scores=int(unique),
        unique_score_ratio=unique / len(ranked),
        v1_unique_score_ratio=c.V1_UNIQUE_SCORE_RATIO,
        pit_coverage_pct=ranked[PIT_FEATURES[:-1]].notna().any(axis=1).mean(),
        top_feature_gains={k: float(v) for k, v in gains.nlargest(10).items()},
        gain_share_by_category=categories,
    )


def execution_cost(delta, raw_prices, items):
    """输入各组合各股票的成交美元额，输出各组合的佣金、规费和滑点。"""
    notional = np.abs(delta)
    shares = notional / raw_prices
    cost = c.SLIPPAGE * notional + us_order_fees(delta, shares, items)
    return cost.sum(axis=1)


def portfolio_test(oos, market, regime, k, permutations=200):
    calendar = market["US.SPY"][0].index
    stocks = sorted(oos.symbol.unique()) + ["US.SPY"]
    opening = pd.DataFrame({s: market[s][0].open for s in stocks}).reindex(calendar)
    marks = opening.ffill()
    raw = pd.DataFrame(
        {s: market[s][0].open * market[s][0].raw_close / market[s][0].close for s in stocks}
    ).reindex(calendar)
    items = json.loads(c.FEES.read_text())["US"]["items"]
    rng = np.random.default_rng(42)
    start = calendar.get_loc(oos.index.min())
    # 行 0/1/2 为模型、等权、SPY，其余为随机对照。所有组合独立承担换仓和期末清仓成本。
    assets = np.zeros((permutations + 3, len(stocks)))
    cash = np.full(permutations + 3, float(c.RESEARCH_CAPITAL))
    costs = np.zeros_like(cash)
    periods = 0
    for i in range(start, len(calendar) - 1 - c.HORIZON_DAYS, c.HORIZON_DAYS):
        date, entry, exit_day = calendar[i], calendar[i + 1], calendar[i + 1 + c.HORIZON_DAYS]
        rows = rank_scores(oos.loc[[date]], k)
        picks = rows.loc[rows.quant_direction == "BUY", "symbol"].tolist()
        pool = rows.loc[rows.vol_filter_pass, "symbol"].tolist()
        exposure = regime.at[date, "target_exposure"]
        weights = np.zeros_like(assets)

        def allocate(row, names, scale):
            if len(names):
                weights[row, [stocks.index(s) for s in names]] = scale / len(names)

        allocate(0, picks, exposure)
        allocate(1, rows.symbol.tolist(), 1.0)
        # SPY 买入持有，仅首期开仓。
        weights[2, -1] = 1.0
        for j in range(permutations):
            allocate(j + 3, rng.choice(pool, len(picks), replace=False), exposure)
        tradable = opening.loc[entry].notna().to_numpy()
        prices = raw.loc[entry].fillna(1.0).to_numpy()
        capital = cash + assets.sum(axis=1)
        # 用净资金定目标仓位，锁定缺少开盘价的旧仓并为交易费用留足现金。
        frozen = assets[:, ~tradable].sum(axis=1)
        weights[:, ~tradable] = 0.0

        def targets(net):
            budget = np.maximum(net - frozen, 0.0)
            scale = np.minimum(net, budget / np.maximum(weights.sum(axis=1), 1e-12))
            target = weights * scale[:, None]
            target[:, ~tradable] = assets[:, ~tradable]
            if periods:
                target[2] = assets[2]
            return target

        net = capital.copy()
        for _ in range(8):
            target = targets(net)
            fee = execution_cost(target - assets, prices, items)
            net = capital - fee
        cash = net - target.sum(axis=1)
        costs += fee
        factor = (marks.loc[exit_day] / marks.loc[entry]).fillna(1.0).to_numpy()
        assets = target * factor
        periods += 1
    if not periods:
        raise ValueError("缺少完整的 20 日样本外持有期")
    if (assets[:, opening.loc[exit_day].isna().to_numpy()] > 0).any():
        raise ValueError("期末有持仓缺少可执行的开盘价")
    fee = execution_cost(-assets, raw.loc[exit_day].fillna(1.0).to_numpy(), items)
    returns = (cash + assets.sum(axis=1) - fee) / c.RESEARCH_CAPITAL - 1
    null = returns[3:]
    return dict(
        start=str(calendar[start + 1].date()),
        end=str(exit_day.date()),
        periods=periods,
        quant=returns[0],
        equal_weight=returns[1],
        spy=returns[2],
        fees=(costs + fee)[:3],
        percentile=100 * (np.sum(null < returns[0]) + 0.5 * np.sum(null == returns[0])) / len(null),
        p=(1 + np.sum(null >= returns[0])) / (1 + len(null)),
        permutations=len(null),
    )


def backtest_report(oos, folds, market, panel, k, diagnostics=None):
    result = oos.dropna(subset=["y_excess"]).copy()
    ranks = result.groupby(level=0)[["pred_score", "y_excess"]].rank()
    ic = ranks.groupby(level=0).apply(lambda g: g.pred_score.corr(g.y_excess)).dropna()
    # 按预测分由低至高分组，同分按代码顺序稳定打破平局。
    ordered = result.sort_values(["pred_score", "symbol"])
    by_date = ordered.groupby(level=0)
    ordered["quintile"] = 1 + (5 * by_date.cumcount() // by_date.symbol.transform("size"))
    quint = ordered.groupby([ordered.index, "quintile"]).y_excess.mean().groupby("quintile").mean()
    port = portfolio_test(oos, market, regime_frame(panel, market), k)
    first, last = ic.index.min(), ic.index.max()
    icir = ic.mean() / ic.std() if ic.std() > 0 else float("nan")
    lines = [
        "# 美股 LightGBM 样本外回测",
        "",
        f"成熟信号区间 {first.date()} 至 {last.date()}，{len(folds)} 个扩展窗口，"
        f"{len(ic)} 个有效截面，{len(result):,} 条成熟预测。",
        "",
        f"20 日超额收益按下一交易日开盘至第 21 个交易日开盘计算，基准为同期 SPY。"
        f"外层和内部验证各隔离 {c.PURGE_GAP_DAYS} 个交易日，同时核验标签实际结束日。"
        "内部验证先要求各日不同分数占比超过 v1 的 22/31，未达到时按最低日占比选树。达到后按平均日 Rank-IC 早停并重训。训练标签在当日截面做 1%/99% 缩尾和去均值。",
        "",
        "## 横截面预测",
        "",
        f"平均日 Rank-IC {ic.mean():.4f}，ICIR {icir:.3f}（日 IC 均值除以标准差），"
        f"正 IC 占比 {(ic > 0).mean():.1%}。相邻 20 日标签重叠，日 IC 不能视为独立观测。",
        "",
        "|预测分组（低→高）|日均远期超额收益|",
        "|---|---:|",
    ]
    if diagnostics:
        d = diagnostics
        lines[2:2] = [
            "## 最新收盘模型诊断",
            "",
            f"成熟 {d['n_scored_mature']} 只，次新 {d['n_young_ipo']} 只，训练 {d['train_rows']:,} 行，"
            f"{d['num_trees']} 棵树。不同预测分 {d['unique_scores']} 个（{d['unique_score_ratio']:.1%}），"
            f"成熟股票 SEC PIT 覆盖率 {d['pit_coverage_pct']:.1%}。",
            "",
            "增益占比 · " + " / ".join(f"{k} {v:.1%}" for k, v in d["gain_share_by_category"].items()),
            "",
            "|增益前十特征|总增益|",
            "|---|---:|",
            *(f"|{k}|{v:.3f}|" for k, v in d["top_feature_gains"].items()),
            "",
        ]
    lines.extend(f"|Q{q}|{v:.2%}|" for q, v in quint.items())
    lines += [
        "",
        "五组严格单调递增：" + ("是" if len(quint) == 5 and (quint.diff().dropna() > 0).all() else "否"),
        "",
        "## 可执行组合",
        "",
        f"{port['start']} 至 {port['end']}，{port['periods']} 个完整持有期。每 20 个交易日等权买入前 {k} 名，"
        "剔除波动最高的 20%。仓位为 20% 除以股票池平均年化波动率，上限 100%，SPY 低于 60 日均线时减半。"
        "QQQ 趋势单独记录。未投入资金按零利率，假设支持碎股。",
        f"各组合以研究本金 {c.RESEARCH_CAPITAL:,} 美元起步，按实际换手及原始股价估算股数，"
        "应用随包美股费表和单边 5 bp 滑点，期末清仓。等权基准每期覆盖当时具备特征的股票。",
        "",
        "|策略|累计净收益|累计费用与滑点（美元）|",
        "|---|---:|---:|",
    ]
    for i, (key, title) in enumerate(
        [("quant", "量化 Top-K"), ("equal_weight", "股票池等权"), ("spy", "SPY 买入持有")]
    ):
        lines.append(f"|{title}|{port[key]:.2%}|{port['fees'][i]:,.2f}|")
    lines += [
        "",
        f"{port['permutations']} 个随机组合匹配日期、波动筛选、持股数与仓位，量化组合处于第 "
        f"{port['percentile']:.1f} 百分位，单侧经验 p = {port['p']:.4f}（含加一修正）。",
        "",
        "固定当前股票名单存在幸存者偏差，退市股票和历史成分变更缺失。复权价用于模拟总回报，"
        "未建模税负、市场冲击和历史费率变化。随机对照只检验当前股票池内的选股效果。",
        "",
        "<details><summary>逐日样本外 Rank-IC</summary>",
        "",
        "|信号日|Rank-IC|",
        "|---|---:|",
    ]
    lines += [f"|{d.date()}|{v:.5f}|" for d, v in ic.items()]
    return "\n".join([*lines, "", "</details>", ""])


def signal_markdown(signal):
    r = signal["regime"]
    lines = [
        f"# 美股量化信号 · {signal['asof']}",
        "",
        f"目标仓位 {r['target_exposure']:.1%}，股票池年化波动率 {r['universe_vol_20d']:.1%}。",
    ]
    for name, rows in (("量化 Top-K", signal["candidates"]), ("持仓与观察", signal["holdings_summary"])):
        lines += ["", "## " + name, "", "|股票|身份|排名|模型分|状态|方向|", "|---|---|---:|---:|---|---|"]
        for q in rows:
            role = (
                "、".join(label for key, label in (("is_held", "持仓"), ("is_watched", "观察")) if q[key])
                or "候选"
            )
            score = "—" if q["pred_score"] is None else f"{q['pred_score']:.5f}"
            lines.append(
                f"|{q['symbol']}|{role}|{q['rank'] or '—'}|{score}|{q['quant_status']}|{q['quant_direction']}|"
            )
    return "\n".join(lines) + "\n"


def write_delivery(path, content):
    if path.exists():
        if path.read_text() == content:
            return
        stamp = path.stat().st_mtime_ns
        with tempfile.NamedTemporaryFile(prefix=f"{path.name}.{stamp}.", dir="/tmp", delete=False) as tmp:
            shutil.copy2(path, tmp.name)
    write_atomic(path, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-bars-only", action="store_true", help="Use frozen local bars without fetching")
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--generate-signal", action="store_true", help="生成信号（默认，回测后也会生成）")
    parser.add_argument("--asof", type=pd.Timestamp)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--holdings-source", choices=["auto", "watchlist", "opend", "none"], default="none")
    parser.add_argument("--watchlist", type=Path, help="Optional JSON file of held or watched symbols")
    parser.add_argument("--output-dir", type=Path, default=c.SIGNALS_DIR)
    parser.add_argument("--us-cash", dest="cash_usd", type=float, help="覆盖可用美元现金")
    parser.add_argument("--trd-env", choices=["REAL", "SIMULATE"], default="REAL")
    parser.add_argument("--held", type=symbols_arg, default=[])
    parser.add_argument("--watch", type=symbols_arg, default=[])
    parser.add_argument("--top-k", type=int, default=c.TOP_K)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k 须为正整数")
    if args.watchlist and args.holdings_source == "none":
        args.holdings_source = "watchlist"
    if args.holdings_source == "watchlist" and args.watchlist is None:
        parser.error("--holdings-source watchlist requires --watchlist FILE")
    tracked, sources, account = load_portfolio(
        args.holdings_source, args.held, args.watch, args.trd_env, watchlist=args.watchlist, cash_usd=args.cash_usd
    )
    market = load_market([*c.US_UNIVERSE, *c.MARKET_FACTORS], args.refresh, allow_errors=True, cached_only=args.cached_bars_only)
    for symbol in tracked.keys() - market.keys():
        try:
            market.update(load_market([symbol], args.refresh, cached_only=args.cached_bars_only))
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            market[symbol] = (
                pd.DataFrame(index=pd.DatetimeIndex([])),
                dict(instrument_type="UNKNOWN", short_name=None, error="bars_unavailable"),
            )
    if args.asof is not None:
        market = {s: (b.loc[: args.asof], m) for s, (b, m) in market.items()}
    core = {s: v for s, v in market.items() if s in (*c.US_UNIVERSE, *c.MARKET_FACTORS)}
    panel = build_panel(core)
    calendar = market["US.SPY"][0].index
    training = panel
    if any(s not in core and m["instrument_type"] == "EQUITY" for s, (_, m) in market.items()):
        panel = build_panel(market)
    signal = generate_signal(
        panel, market, tracked, sources, calendar[-1], args.top_k, training_panel=training, account=account
    )
    if args.backtest:
        scored, folds = walk_forward(training, calendar)
        report = c.PACKAGE_DIR / "quant_backtest_report.md"
        write_delivery(
            report, backtest_report(scored, folds, core, training, args.top_k, signal["model_diagnostics"])
        )
        print(report)
    stem = args.output_dir / ("us_signal_" + signal["asof"])
    write_delivery(
        stem.with_suffix(".json"), json.dumps(signal, indent=2, ensure_ascii=False, allow_nan=False)
    )
    write_delivery(stem.with_suffix(".md"), signal_markdown(signal))
    print(stem.with_suffix(".json"), "持仓来源", ",".join(sources))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--read-positions"]:
        print("POSITIONS=" + json.dumps(opend_positions(sys.argv[2]), allow_nan=False))
    else:
        main()
