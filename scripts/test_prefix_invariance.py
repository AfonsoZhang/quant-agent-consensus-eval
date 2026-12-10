#!/usr/bin/env python3
"""Offline prefix-invariance checks. Run directly with python3."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trading_eval import config as c, pit_fundamentals as pit, us_quant as quant


SYMBOLS = tuple("US." + ticker for ticker in "NVDA AMD MSFT JPM GS XOM WMT LLY".split())
DATES = pd.bdate_range("2021-01-04", periods=420, name="date")
TOP_K = 3


def same_frame(prefix, full):
    """Compare already selected numeric columns, including the entire keyed row set."""
    pd.testing.assert_index_equal(prefix.index, full.index)
    pd.testing.assert_index_equal(prefix.columns, full.columns)
    assert len(prefix) and prefix.index.is_unique
    for column in prefix:
        a, b = prefix[column].to_numpy(), full[column].to_numpy()
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=column)
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12, err_msg=column)


def markets(cut):
    prefix, full = {}, {}
    rng = np.random.default_rng(817)
    future = DATES > cut
    for i, symbol in enumerate((*SYMBOLS, *c.MARKET_FACTORS)):
        close = 80 * np.exp(rng.normal(0.0003, 0.009 + i * 0.0003, len(DATES)).cumsum())
        bars = pd.DataFrame(dict(open=close * 0.998, high=close * 1.01, low=close * 0.99,
                                 close=close, raw_close=close,
                                 volume=rng.integers(100_000, 900_000, len(DATES))), index=DATES)
        meta = {"instrument_type": "EQUITY" if symbol in SYMBOLS else "ETF"}
        prefix[symbol] = bars.loc[:cut].copy(), meta
        bars.loc[future, ["open", "high", "low", "close", "raw_close"]] *= 5 if i % 2 else 0.1
        bars.loc[future, "volume"] *= 1000
        full[symbol] = bars, meta
    return prefix, full


def companyfacts(company_id, cut):
    tags = {}
    metrics = (("Revenues", "USD", 1000), ("OperatingIncomeLoss", "USD", 150),
               ("NetIncomeLoss", "USD", 80), ("EarningsPerShareDiluted", "USD/shares", 0.8),
               ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", 100))
    for tag, unit, base in metrics:
        entries = []
        for i, quarter in enumerate(pd.period_range("2019Q1", "2022Q3", freq="Q")):
            end = quarter.end_time.normalize()
            filed = end + pd.Timedelta(days=30)
            entries.append(dict(start=str(quarter.start_time.date()), end=str(end.date()),
                                filed=str(filed.date()), val=base * (1 + 0.05 * i + 0.1 * company_id)))
        if tag == "NetIncomeLoss":
            # Restate the latest known quarter twice. The T filing first zeros its profit.
            latest = max((e for e in entries if e["filed"] < str(cut.date())), key=lambda e: e["end"])
            for filed, value in ((cut, 0), (cut + pd.offsets.BDay(), 1e8)):
                entries.append(dict(latest, filed=str(filed.date()), val=value))
        tags[tag] = {"units": {unit: entries}}
    return {"facts": {"us-gaap": tags}}


def facts_before(company, cut):
    tags = {}
    for tag, fact in company["facts"]["us-gaap"].items():
        tags[tag] = {"units": {unit: [e for e in rows if e["filed"] < str(cut.date())]
                               for unit, rows in fact["units"].items()}}
    return {"facts": {"us-gaap": tags}}


def pit_histories(cut, prefix, full):
    history_a, history_b = {}, {}
    next_day = DATES[DATES.get_loc(cut) + 1]
    for i, symbol in enumerate(SYMBOLS):
        company = companyfacts(i, cut)
        history_a[symbol] = pit.reconstruct(facts_before(company, cut))
        history_b[symbol] = pit.reconstruct(company)
        a = pit.align_pit_daily(prefix[symbol][0], history_a[symbol])
        b = pit.align_pit_daily(full[symbol][0], history_b[symbol])
        same_frame(a, b.loc[:cut])
        # Net margin is price-independent. Only the boundary amendment lowers it.
        assert b.loc[cut, "pit_net_margin"] == b.iloc[DATES.get_loc(cut) - 1].pit_net_margin
        assert b.loc[next_day, "pit_net_margin"] < b.loc[cut, "pit_net_margin"]
        assert b.loc[next_day, "pit_days_since_filing"] == (next_day - cut).days
    return history_a, history_b


def keyed(panel):
    return panel.set_index("symbol", append=True).sort_index()


def train_and_rank(panel, calendar, cut):
    train = quant.purged_train(panel, calendar, start=cut)
    # Independent oracle: entry at next open, exit HORIZON_DAYS sessions later.
    offset = 1 + c.HORIZON_DAYS
    positions = calendar.get_indexer(train.index)
    ends = positions + offset
    assert (positions >= 0).all() and (ends < calendar.get_loc(cut)).all()
    np.testing.assert_array_equal(train.label_end_date.to_numpy(), calendar[ends].to_numpy())
    params = dict(random_state=17, n_jobs=1, deterministic=True, force_col_wise=True,
                  n_estimators=16, min_child_samples=12)
    model = quant.fit_model(train, calendar, params)
    today = panel.loc[[cut]].copy()
    today["pred_score"] = model.predict(today[quant.FEATURES])
    ranks = quant.rank_scores(today, TOP_K).set_index("symbol")
    assert np.isfinite(ranks.pred_score).all() and ranks.pred_score.nunique() > 1
    return train.assign(target=quant.training_target(train)), ranks


def check_cut(cut):
    prefix, full = markets(cut)
    cal = prefix["US.SPY"][0].index
    hist_a, hist_b = pit_histories(cut, prefix, full)
    print("PASS PIT alignment and boundary filing", cut.date())
    same_frame(quant.macro_features(prefix, cal), quant.macro_features(full, DATES).loc[:cut])
    a = quant.build_panel(prefix, pit_history=hist_a)
    b = quant.build_panel(full, pit_history=hist_b)
    assert set(a.loc[cut].symbol) == set(SYMBOLS)
    assert np.isfinite(a.loc[cut, quant.FEATURES].to_numpy()).all()
    same_frame(keyed(a)[quant.FEATURES], keyed(b.loc[:cut])[quant.FEATURES])
    print("PASS macro and panel features", cut.date())

    boundary = DATES[DATES.get_loc(cut) - 1 - c.HORIZON_DAYS]
    assert (b.loc[boundary].label_end_date == cut).all() and b.loc[boundary].y_excess.notna().all()
    train_a, ranks_a = train_and_rank(a, cal, cut)
    train_b, ranks_b = train_and_rank(b, DATES, cut)
    columns = [*quant.FEATURES, "y_excess", "target"]
    same_frame(keyed(train_a)[columns], keyed(train_b)[columns])
    same_frame(ranks_a[["pred_score"]].sort_index(), ranks_b[["pred_score"]].sort_index())
    assert ranks_a.head(TOP_K).index.equals(ranks_b.head(TOP_K).index)
    buys_a = ranks_a.index[ranks_a.quant_direction == "BUY"]
    buys_b = ranks_b.index[ranks_b.quant_direction == "BUY"]
    assert len(buys_a) == TOP_K and buys_a.equals(buys_b)
    print("PASS purged training, scores and Top-K", cut.date())

    future_a = prefix["US.SPY"][0][["close"]].shift(-1)
    future_b = full["US.SPY"][0][["close"]].shift(-1).loc[:cut]
    try:
        same_frame(future_a, future_b)
    except AssertionError:
        print("PASS next-close leakage detected", cut.date())
    else:
        raise AssertionError("Canary accepted a next-close feature at the cutoff")


if __name__ == "__main__":
    for cutoff in DATES[[323, 389]]:
        try:
            check_cut(cutoff)
        except Exception:
            print("FAIL prefix invariance", cutoff.date(), file=sys.stderr, flush=True)
            raise
