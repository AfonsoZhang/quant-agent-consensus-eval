"""美股评测离线回归。直接执行，失败返回非零退出码。"""

import copy
import json
import os
import socket
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pandas as pd
import requests
from jsonschema import Draft202012Validator, ValidationError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"
from . import config as c
from . import data_fetch as data
from . import us_quant as quant
from .agents import SCHEMAS
from .gates import GATE_KEYS, evaluate_costwall, evaluate_gates, portfolio_action
from .llm_client import LLMClient, RoleError, check_grounding
from .review_shadow import outcomes, review, spearman
from .run_eval import run
from .signal_loader import load_signal
from .us_bars import parse_chart, symbol_code
from .veto_rules import evaluate_rules


def setUpModule():
    def offline(*args, **kwargs):
        raise AssertionError("离线测试禁止联网")

    for target in (
        (requests.sessions.Session, "request"),
        (socket, "create_connection"),
        (socket.socket, "connect"),
    ):
        guard = patch.object(*target, offline)
        guard.start()
        unittest.addModuleCleanup(guard.stop)


def market_fixture():
    days = pd.bdate_range("2023-01-02", periods=590, name="date")
    market = {}
    for i, s in enumerate([*c.BENCHMARKS, *(f"US.S{i}" for i in range(8)), "US.ANT", "US.BITO", "US.SPCX"]):
        rng = np.random.default_rng(100 + i)
        prices = (50 + i) * np.exp(np.cumsum(rng.normal(0.0003, 0.009 + i * 0.0004, len(days))))
        b = pd.DataFrame(
            dict(
                open=prices * 0.999,
                high=prices * 1.02,
                low=prices * 0.98,
                close=prices,
                raw_close=prices,
                volume=rng.integers(10000, 50000, len(days)),
            ),
            index=days,
        )
        if s == "US.ANT":
            b = b.tail(13)
        if s == "US.SPCX":
            b = b.tail(124)
        kind = "ETF" if s in (*c.BENCHMARKS, "US.BITO") else "EQUITY"
        market[s] = (b, dict(short_name=s, instrument_type=kind))
    return market


ASOF = "2026-12-08"


def packet(symbol="US.DEMO", etf=False):
    evidence = {k: [] for k in data.SOURCE_NAMES}
    for source, fields in (
        ("bars", dict(id="BAR-1", history_bars=124)),
        ("news", dict(id="NEWS-1")),
        ("financials", dict(id="FIN-1", operatingMargins=0.1)),
        ("filings", dict(id="SEC-1", form="10-Q")),
        ("earnings", dict(id="EARN-1", surprisePercent=0.03)),
        ("analysts", dict(id="ANALYST-1")),
    ):
        evidence[source] = [dict(title=source, date=ASOF, **fields)]
    return dict(
        symbol=symbol,
        asof=ASOF,
        instrument_type="ETF" if etf else "EQUITY",
        evidence=evidence,
        source_status={k: dict(status="ok" if v else "empty", count=len(v)) for k, v in evidence.items()},
    )


def candidate(s="US.DEMO", held=False):
    return dict(
        symbol=s,
        name="Demo",
        quant_direction="BUY",
        quant_status="SCORED",
        rank=1,
        pred_score=0.05,
        is_held=held,
        is_watched=False,
        is_top_candidate=True,
        vol_20d=0.2,
        dd_60d=-0.1,
    )


class QuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = market_fixture()
        cls.calendar = cls.market["US.SPY"][0].index
        cls.panel = quant.build_panel(cls.market, pit_history={})
        cls.params = dict(n_estimators=12, n_jobs=1, min_child_samples=12)

    def test_adjusted_bars_and_incomplete_session(self):
        time = datetime(2026, 12, 9, 12, tzinfo=c.US_TZ)
        stamps = [int(datetime(2026, 12, i, 9, 30, tzinfo=c.US_TZ).timestamp()) for i in range(4, 10)]
        raw = [100, 50, 52, 0, None, 60]
        q = dict(open=raw, high=raw, low=raw, close=raw, volume=[100] * 6)
        chart = {
            "chart": {
                "result": [
                    dict(
                        meta={"instrumentType": "EQUITY"},
                        timestamp=stamps,
                        indicators=dict(quote=[q], adjclose=[{"adjclose": [50, 50, None, 10, 12, 60]}]),
                    )
                ]
            }
        }
        bars, meta = parse_chart(chart, time)
        np.testing.assert_equal(bars.close.to_numpy(), [50, 50, 52])
        self.assertEqual(bars.open.iloc[0], 50)
        self.assertEqual(bars.raw_close.iloc[0], 100)
        self.assertEqual(meta["instrument_type"], "EQUITY")
        with self.assertRaises(ValueError):
            symbol_code("../broken")

    def test_features_hand_calculation_and_pit(self):
        t = 300
        d = self.calendar[t]
        s = self.market["US.S0"][0]
        spy = self.market["US.SPY"][0]
        row = self.panel.loc[d].set_index("symbol").loc["US.S0"]
        self.assertEqual(len(quant.FEATURES), 48)
        self.assertAlmostEqual(row.ret_20d, s.close.iloc[t] / s.close.iloc[t - 20] - 1)
        self.assertAlmostEqual(
            row.rel_spy_20d, row.ret_20d - (spy.close.iloc[t] / spy.close.iloc[t - 20] - 1)
        )
        self.assertAlmostEqual(row.dist_252d_high, s.close.iloc[t] / s.high.iloc[t - 251 : t + 1].max() - 1)
        self.assertAlmostEqual(row.ma60_gap, s.close.iloc[t] / s.close.iloc[t - 59 : t + 1].mean() - 1)
        self.assertAlmostEqual(row.vol_20d, s.close.pct_change().iloc[t - 19 : t + 1].std() * np.sqrt(252))
        self.assertAlmostEqual(
            row.y_excess,
            s.open.iloc[t + 21] / s.open.iloc[t + 1] - spy.open.iloc[t + 21] / spy.open.iloc[t + 1],
        )
        self.assertEqual(row.label_end_date, self.calendar[t + 21])
        truncated = {s: (b.loc[:d], m) for s, (b, m) in self.market.items()}
        before = quant.build_panel(truncated, pit_history={})
        pd.testing.assert_frame_equal(before.loc[[d], quant.FEATURES], self.panel.loc[[d], quant.FEATURES])
        self.assertTrue(before.loc[[d], "y_excess"].isna().all())
        self.assertFalse(self.panel.symbol.isin(["US.SPCX", "US.ANT"]).any())
        self.assertEqual(self.panel.bar_count.min(), 252)

    def test_both_purge_constraints_and_fold_targets(self):
        for split in (self.calendar[370], self.calendar[480]):
            dirty = self.panel.copy()
            affected = self.calendar[320]
            dirty.loc[affected, "label_end_date"] = split
            train = quant.purged_train(dirty, self.calendar, split)
            self.assertNotIn(affected, train.index)
            self.assertTrue((train.label_end_date < split).all())
            self.assertGreaterEqual(
                self.calendar.get_loc(split) - self.calendar.get_loc(train.index.max()) - 1, 21
            )
            target = quant.training_target(train)
            self.assertLess(target.groupby(level=0).mean().abs().max(), 1e-10)
        vals = pd.DataFrame({"y_excess": [0, 1, 2, 100]}, index=[self.calendar[0]] * 4)
        expected = np.array([0.03, 1, 2, 97.06])
        np.testing.assert_allclose(quant.training_target(vals), expected - expected.mean())

    def test_validation_rank_ic_weights_dates_equally(self):
        dates = pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 2)
        rows = pd.DataFrame({"y_excess": [0.1, 0.2, 0.3, 10.0, 11.0]}, index=dates)
        metric = quant.validation_rank_ic(rows)
        self.assertEqual(metric(None, [3, 2, 1, 0, 20]), ("resolution_then_rank_ic", 0.0, True))
        self.assertEqual(metric(None, [1, 2, 3, 4, 4]), ("resolution_then_rank_ic", -1.5, True))

    def test_walk_forward_portfolio_and_live(self):
        oos, folds = quant.walk_forward(self.panel, self.calendar, 120, 45, self.params)
        self.assertGreater(len(folds), 2)
        self.assertTrue(np.isfinite(oos.pred_score).all())
        self.assertTrue(all(f["label_end"] < f["start"] for f in folds))
        regime = quant.regime_frame(self.panel, self.market)
        p = quant.portfolio_test(oos, self.market, regime, 3, permutations=15)
        self.assertGreater(p["periods"], 0)
        self.assertTrue(1 / 16 <= p["p"] <= 1)
        self.assertTrue((p["fees"] > 0).all())
        tracked, src = quant.holdings("none", ["US.ANT", "US.BITO", "US.SPCX"], ["US.S0"])
        sig = quant.generate_signal(self.panel, self.market, tracked, src, self.calendar[-1], 3, self.params)
        self.assertEqual(len(sig["candidates"]), 3)
        held = {r["symbol"]: r for r in sig["holdings_summary"]}
        for symbol in ("US.ANT", "US.SPCX"):
            self.assertEqual(
                (held[symbol]["quant_status"], held[symbol]["quant_direction"]),
                ("YOUNG_IPO_TRACK", "IPO_TRACK"),
            )
            self.assertIsNone(held[symbol]["pred_score"])
        self.assertEqual(held["US.BITO"]["quant_status"], "ETF_OUT_OF_EQUITY_MODEL")
        self.assertEqual(sig["model_diagnostics"]["n_young_ipo"], 2)
        self.assertEqual(sig["model_diagnostics"]["n_scored_mature"], 8)
        self.assertAlmostEqual(sum(sig["model_diagnostics"]["gain_share_by_category"].values()), 1.0)
        self.assertEqual(len(sig["model_diagnostics"]["top_feature_gains"]), 10)
        self.assertTrue(held["US.S0"]["is_watched"])
        self.assertTrue(all(r["vol_filter_pass"] for r in sig["candidates"]))
        self.assertTrue(0 < sig["regime"]["target_exposure"] <= 1)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "signal.json"
            path.write_text(json.dumps(sig, allow_nan=False))
            selected = load_signal(path, top_n=1)["candidates"]
            self.assertEqual({q["symbol"] for q in selected}, {*held, sig["candidates"][0]["symbol"]})
            self.assertEqual(len(selected), len({q["symbol"] for q in selected}))
            self.assertEqual(len(load_signal(path, top_n=1, include_held=False)["candidates"]), 1)
            self.assertIsNone(load_signal(path, "US.ANT")["candidates"][0]["rank"])

    def test_transaction_costs_and_position_sources(self):
        fees = json.loads(c.FEES.read_text())["US"]["items"]
        vals = quant.execution_cost(np.array([[1000.0, 0.0], [-1000.0, 0.0]]), np.array([100.0, 50.0]), fees)
        buy = 0.5 + 0.99 + 1 + 0.03 + 0.00003
        np.testing.assert_allclose(vals, [buy, buy + 0.0206 + 0.01])
        with tempfile.TemporaryDirectory() as t:
            w = Path(t) / "watch.json"
            w.write_text(
                json.dumps(
                    {"symbols": [dict(code="US.S0", role="watch"), dict(code="HK.00700", role="held")]}
                )
            )
            with patch.object(
                quant,
                "read_opend",
                return_value={
                    "positions": {"US.S0": {"held_qty": 3}},
                    "account": {"cash_usd": 40, "position_value_usd": 300, "source": "opend"},
                },
            ):
                rows, sources = quant.holdings("auto", watchlist=w)
                self.assertEqual(set(rows), {"US.S0"})
                self.assertTrue(rows["US.S0"]["is_watched"] and rows["US.S0"]["is_held"])
                self.assertEqual(rows["US.S0"]["held_qty"], 3)
            with patch.object(quant, "read_opend", side_effect=OSError):
                rows, src = quant.holdings("auto", watchlist=w)
                self.assertIn("opend-unavailable", src)
                self.assertFalse(rows["US.S0"]["is_held"])
                with self.assertRaises(RuntimeError):
                    quant.holdings("opend")


class AccountAndCostwallTests(unittest.TestCase):
    def test_opend_uses_currency_specific_cash_and_us_positions(self):
        frame = pd.DataFrame(
            [
                dict(code=s, qty=qty, nominal_price=p, cost_price=1, pl_ratio=2)
                for s, qty, p in [
                    ("US.ABC", 3, 20),
                    ("HK.00700", 100, 900),
                    ("US.ETF", 0.5, 80),
                    ("US.ZERO", 0, 55),
                ]
            ]
        )
        market = "US"
        cash_column = f"{market.lower()}_cash"
        funds = pd.DataFrame([{"currency": "HKD", "cash": 88888, cash_column: 125.25, "acc_id": "dummy"}])
        snap = quant.opend_summary(frame, funds)
        account = dict(cash_usd=125.25, position_value_usd=100.0, source="opend")
        self.assertEqual(snap["account"], account)
        self.assertEqual(set(snap["positions"]), {"US.ABC", "US.ETF"})
        self.assertNotIn("acc_id", json.dumps(snap))
        self.assertIsNone(quant.opend_summary(frame, funds.drop(columns=cash_column))["account"]["cash_usd"])
        self.assertEqual(quant.opend_summary(frame.iloc[:0], funds)["account"]["position_value_usd"], 0.0)
        with patch.object(quant, "read_opend", return_value=snap):
            _, _, override = quant.load_portfolio("opend", cash_usd=0.0)
            self.assertEqual(override, dict(cash_usd=0.0, position_value_usd=100.0, source="cli"))
        self.assertEqual(quant.load_portfolio("none")[2], c.account_summary())

    def test_integer_round_trip_fees(self):
        for budget, qty, fee, status in [(200, 2, 4.012012, "FAIL_TOO_SMALL"), (1000, 10, 4.07066, "PASS")]:
            with self.subTest(budget=budget):
                wall = evaluate_costwall(100, budget + 9)
                self.assertEqual(wall["status"], status)
                self.assertEqual(wall["pass"], status == "PASS")
                self.assertEqual(wall["shares"], qty)
                self.assertEqual(wall["notional_usd"], budget)
                self.assertAlmostEqual(wall["rt_fee_usd"], fee)
                self.assertAlmostEqual(wall["rt_fee_pct"], fee / budget)
        self.assertEqual(evaluate_costwall(0.1, 1)["shares"], 10)
        for price, cash in [(201, 200), (100, 0), (100, None), (None, 200)]:
            wall = evaluate_costwall(price, cash)
            self.assertEqual(wall["status"], "FAIL_NO_CASH")
            self.assertFalse(wall["pass"])
            self.assertEqual(wall["shares"], 0)
            self.assertIsNone(wall["rt_fee_pct"])
        self.assertEqual(evaluate_costwall(201, 200)["reason"], "COSTWALL_FAIL: 预算不足 1 股")
        self.assertFalse(evaluate_costwall(100, 1000, 0.004)["pass"])

    def test_tickets_after_consensus_and_report_trace(self):
        selected = [candidate("US.ONE"), candidate("US.TWO"), candidate("US.THREE")]
        signal = dict(
            asof=ASOF,
            mode="us_lightgbm",
            regime={},
            candidates=selected,
            account=dict(cash_usd=400.0, position_value_usd=100.0, source="opend"),
        )

        def evidence(q, d):
            p = packet(q["symbol"])
            p["evidence"]["bars"][0].update(raw_close=100.0, close=9.0)
            return p

        decisions = {}

        def agents(client, q, *args):
            return dict(
                judge=dict(direction=decisions.get(q["symbol"], "NEUTRAL"), confidence=0.9),
                roles={},
                status="ok",
            )

        with tempfile.TemporaryDirectory() as t, patch("trading_eval.run_eval.evaluate_agents", agents):
            for overrides, directions, expected_budget, expected_status in [
                ({}, {}, 400, "FAIL_TOO_SMALL"),
                ({}, {"US.ONE": "BUY", "US.TWO": "BUY"}, 200, "FAIL_TOO_SMALL"),
                ({"cash_usd": 2000}, {"US.ONE": "BUY", "US.TWO": "BUY"}, 1000, "PASS"),
                ({"ticket_usd": 1000, "max_rt_fee_pct": 0.003}, {}, 1000, "FAIL_TOO_SMALL"),
            ]:
                decisions = directions
                dest = run(
                    signal, backend="mock", output_dir=t, fetcher=evidence, shadow_log=None, **overrides
                )
                report = json.loads((dest / "eval_report.json").read_text())
                md = (dest / "eval_report.md").read_text()
                self.assertIn("可用美金", md)
                self.assertIn("建议股数|往返费率|费率门禁", md)
                self.assertEqual(report["account"]["source"], "cli" if "cash_usd" in overrides else "opend")
                self.assertEqual(report["account"]["position_value_usd"], 100.0)
                traces = [json.loads(line) for line in (dest / "eval_trace.jsonl").read_text().splitlines()]
                for stock, trace in zip(report["stocks"], traces, strict=True):
                    wall = stock["costwall"]
                    self.assertEqual(trace["costwall"], wall)
                    self.assertEqual(wall["price_usd"], 100.0)
                    self.assertEqual(wall["budget_usd"], expected_budget)
                    self.assertEqual(wall["status"], expected_status)
                    invest = stock["quant"]["symbol"] in directions
                    self.assertEqual(stock["gates"][GATE_KEYS[0]]["decision"], "INVEST" if invest else "SKIP")
                    self.assertEqual(
                        "实盘可执行性：费率超红线" in stock["portfolio_action"],
                        invest and expected_status == "FAIL_TOO_SMALL",
                    )
                    self.assertIn(stock["portfolio_action"], md)


class RulesTests(unittest.TestCase):
    def test_every_equity_rule(self):
        base = packet()
        check = lambda p: evaluate_rules(candidate(), p, ASOF)["rules"]
        self.assertEqual([r["severity"] for r in check(base)], ["PASS"] * 9)
        for i, source, fields, severity in (
            (0, "filings", dict(form="8-K", items="1.03"), "VETO"),
            (0, "filings", dict(form="25-NSE", primaryDocDescription=""), "WARN"),
            (0, "filings", dict(form="25-NSE", primaryDocDescription="DEMO common stock"), "VETO"),
            (1, "news", dict(title="SEC charges Demo with fraud"), "VETO"),
            (1, "news", dict(title="Demo faces regulatory probe"), "WARN"),
            (2, "earnings", dict(next_earnings="2026-12-11"), "VETO"),
            (3, "filings", dict(form="424B5"), "WARN"),
            (4, "financials", dict(shortPercentOfFloat=0.30), "VETO"),
            (5, "financials", dict(operatingMargins=-0.2, freeCashflow=-1), "VETO"),
            (6, "earnings", dict(surprisePercent=-0.25), "VETO"),
        ):
            with self.subTest(source=source, fields=fields):
                p = copy.deepcopy(base)
                p["evidence"][source][0].update(fields)
                self.assertEqual(check(p)[i]["severity"], severity)
                self.assertTrue(check(p)[i]["evidence_ids"])
        p = copy.deepcopy(base)
        p["evidence"]["insiders"] = [
            dict(date=ASOF, trade_date=ASOF, owner=str(n), id=f"SEC-{10 + n}") for n in (1, 2, 2)
        ]
        self.assertEqual(check(p)[7]["severity"], "PASS")
        p["evidence"]["insiders"].append(dict(date=ASOF, trade_date=ASOF, owner="3", id="SEC-13"))
        self.assertEqual(check(p)[7]["severity"], "WARN")
        for source in ("news", "bars", "filings", "financials"):
            p = copy.deepcopy(base)
            p["evidence"][source] = []
            self.assertEqual(check(p)[8]["severity"], "VETO")
        p = copy.deepcopy(base)
        p["evidence"]["news"][0]["title"] = "Peer files for bankruptcy"
        p["evidence"]["filings"][0].update(form="25-NSE", date="2025-01-01")
        self.assertEqual(check(p)[0]["severity"], "PASS")

    def test_late_notice_needs_later_matching_form(self):
        def filing(form, day, ref):
            return dict(form=form, filingDate=day, date=day, title=form, id=ref)

        for form in ("10-Q", "10-K"):
            p = packet()
            reports = p["evidence"]["filings"] = [
                filing("NT " + form, "2026-12-04", "SEC-1"),
                filing(form, "2026-12-04", "SEC-2"),
                filing("10-K" if form == "10-Q" else "10-Q", "2026-12-05", "SEC-3"),
                filing(form, "2026-12-09", "SEC-4"),  # 尚未到达的披露日
            ]
            rule = evaluate_rules(candidate(), p, ASOF)["rules"][0]
            self.assertEqual((rule["severity"], rule["evidence_ids"]), ("VETO", ["SEC-1"]))
            self.assertIn("正式财报尚未补交", rule["summary"])
            reports.append(filing(form, "2026-12-07", "SEC-5"))
            rule = evaluate_rules(candidate(), p, ASOF)["rules"][0]
            self.assertEqual(rule["severity"], "WARN")
            self.assertEqual(set(rule["evidence_ids"]), {"SEC-1", "SEC-5"})
            self.assertIn("后续已补交正式财报", rule["summary"])

    def test_r08_counts_only_distinct_sellers(self):
        p = packet()
        trades = p["evidence"]["insiders"] = [
            dict(id=f"SEC-{i}", owner=str(i), date=ASOF, trade_date=ASOF, code=code)
            for i, code in enumerate(("S", "P", "S", "P"), 1)
        ]
        self.assertEqual(evaluate_rules(candidate(), p, ASOF)["rules"][7]["severity"], "PASS")
        trades[1]["code"] = "S"
        rule = evaluate_rules(candidate(), p, ASOF)["rules"][7]
        self.assertEqual(rule["severity"], "WARN")
        self.assertEqual(set(rule["evidence_ids"]), {"SEC-1", "SEC-2", "SEC-3"})

    def test_etf_exemptions(self):
        p = packet(etf=True)
        for key in ("financials", "filings", "earnings", "insiders", "facts"):
            p["evidence"][key] = []
            p["source_status"][key]["status"] = "skipped_etf"
        rules = evaluate_rules(candidate(), p, ASOF)["rules"]
        for idx in (2, 3, 5, 6, 7):
            self.assertEqual(
                (rules[idx]["severity"], rules[idx]["summary"]), ("PASS", "ETF 跳过公司财报/股权规则")
            )
        self.assertEqual(rules[8]["severity"], "PASS")
        p["source_status"]["news"]["status"] = "error"
        self.assertEqual(evaluate_rules(candidate(), p, ASOF)["verdict"], "VETO")

    def test_gates_and_actions(self):
        for q in ("BUY", "NEUTRAL", "SELL", "HOLD_REVIEW"):
            for layer in ("PASS", "WARN", "VETO"):
                for agent in ("BUY", "NEUTRAL", "SELL"):
                    for conf in (0.54, 0.55, 1.0):
                        g = evaluate_gates(q, layer, agent, conf)
                        allow = q == "BUY" and layer != "VETO"
                        self.assertEqual(
                            [g[k]["size"] for k in GATE_KEYS],
                            [
                                float(allow and agent == "BUY" and conf >= 0.55),
                                float(allow and agent != "SELL"),
                                ({"BUY": 1.0, "NEUTRAL": 0.5, "SELL": 0.0}[agent] if allow else 0.0),
                            ],
                        )
        for held, status, q, layer, agent, expected in (
            (True, "SCORED", "BUY", "VETO", "BUY", "持仓预警"),
            (True, "SCORED", "BUY", "PASS", "SELL", "持仓预警"),
            (True, "INSUFFICIENT_HISTORY", "HOLD_REVIEW", "PASS", "NEUTRAL", "持仓跟踪"),
            (True, "SCORED", "BUY", "PASS", "BUY", "双确认持仓"),
            (True, "SCORED", "SELL", "PASS", "BUY", "量化转弱"),
            (True, "SCORED", "NEUTRAL", "PASS", "BUY", "继续持有观察"),
            (False, "SCORED", "BUY", "PASS", "BUY", "双确认可投入"),
            (False, "SCORED", "BUY", "WARN", "NEUTRAL", "暂不投入"),
            (False, "SCORED", "BUY", "VETO", "BUY", "不投入"),
        ):
            g = evaluate_gates(q, layer, agent, 0.7)
            self.assertTrue(
                portfolio_action(
                    dict(is_held=held, quant_status=status, quant_direction=q), g, layer, agent
                ).startswith(expected)
            )


class EvidenceAndAgentsTests(unittest.TestCase):
    def test_sec_header_retry_backoff_and_terminal_errors(self):
        default_agent = "QuantAgentConsensusEval/1.0 (open-research@example.org)"
        headers = {
            "User-Agent": os.getenv("SEC_USER_AGENT", default_agent),
            "Accept-Encoding": "gzip, deflate",
        }
        url = "https://www.sec.gov/Archives/example.xml"
        with patch.object(data.time, "sleep") as sleep, patch.object(data.requests, "get") as get:
            ok = Mock(status_code=200)
            get.side_effect = [requests.Timeout(), Mock(status_code=503), ok]
            self.assertIs(data.sec_get(url), ok)
            self.assertEqual(get.call_args_list, [call(url, headers=headers, timeout=(6, 20))] * 3)
            self.assertEqual([c.args[0] for c in sleep.call_args_list if c.args[0] > 0.22], [0.8, 1.8])
            get.reset_mock()
            get.side_effect = requests.ConnectionError()
            with self.assertRaises(requests.ConnectionError):
                data.sec_get(url)
            self.assertEqual(get.call_count, 3)
            get.reset_mock()
            forbidden = Mock(status_code=403)
            forbidden.raise_for_status.side_effect = requests.HTTPError("403")
            get.side_effect = [forbidden]
            with self.assertRaises(requests.HTTPError):
                data.sec_get(url)
            self.assertEqual(get.call_count, 1)

    def test_form4_totals_and_partial_failures(self):
        def tx(code, day, shares, price):
            return f"""<nonDerivativeTransaction>
                <transactionDate><value>{day}</value></transactionDate>
                <transactionCoding><transactionCode>{code}</transactionCode></transactionCoding>
                <transactionAmounts><transactionShares><value>{shares}</value></transactionShares>
                <transactionPricePerShare><value>{price}</value></transactionPricePerShare></transactionAmounts>
                </nonDerivativeTransaction>"""

        owner = """<reportingOwner><reportingOwnerId><rptOwnerCik>000123</rptOwnerCik>
            <rptOwnerName>Example Officer</rptOwnerName></reportingOwnerId>
            <reportingOwnerRelationship><officerTitle>CFO</officerTitle></reportingOwnerRelationship>
            </reportingOwner>"""
        transactions = (
            tx("S", "2026-12-06", 10, 12)
            + tx("S", "2026-12-07", 30, 16)
            + tx("P", "2026-12-07", 5, 9)
            + tx("A", "2026-12-07", 200, 0)
        )
        xml = f"""<ownershipDocument xmlns="urn:test">{owner}<aff10b5One>1</aff10b5One>
                  <nonDerivativeTable>{transactions}</nonDerivativeTable></ownershipDocument>"""
        forms = [
            dict(form="4", date=ASOF, accessionNumber=f"000-{i:02d}", primaryDocument="xsl/form4.xml")
            for i in range(12)
        ]
        cutoff = datetime.fromisoformat(ASOF).date()
        empty = Mock(content=f"<ownershipDocument>{owner}</ownershipDocument>".encode())
        failures = []
        with patch.object(
            data,
            "sec_get",
            side_effect=[
                Mock(content=b"broken"),
                requests.HTTPError("403"),
                Mock(content=xml.encode()),
                *([empty] * 7),
            ],
        ) as sec:
            rows = data.insider_sales(forms, "0000123", cutoff, failed_filings=failures)
            self.assertEqual(sec.call_count, 10)
            self.assertTrue(sec.call_args_list[0].args[0].endswith("/123/00011/form4.xml"))
        self.assertEqual(len(failures), 2)
        sale, buy = sorted(rows, key=lambda r: r["code"], reverse=True)
        self.assertEqual(
            (sale["code"], sale["shares"], sale["avg_price_usd"], sale["value_usd"]), ("S", 40, 15, 600)
        )
        self.assertEqual(
            (buy["code"], buy["shares"], buy["avg_price_usd"], buy["value_usd"]), ("P", 5, 9, 45)
        )
        self.assertEqual(sale["trade_dates"], ["2026-12-06", "2026-12-07"])
        self.assertEqual(sale["trade_date"], "2026-12-07")
        self.assertIn("出售", sale["title"])
        self.assertIn("买入", buy["title"])
        for r in rows:
            self.assertEqual(
                (r["owner"], r["owner_name"], r["officer_title"]), ("000123", "Example Officer", "CFO")
            )
            self.assertTrue(r["is_10b5_1"])
            self.assertEqual((r["date"], r["accessionNumber"]), (ASOF, "000-09"))
        with patch.object(data, "sec_get", side_effect=[empty, requests.Timeout()]):
            self.assertEqual(data.insider_sales(forms[:2], "123", cutoff), [])
        with patch.object(data, "sec_get", side_effect=[requests.Timeout(), Mock(content=b"<html/>")]):
            with self.assertRaisesRegex(ValueError, "2 份 Form 4 明细均失败"):
                data.insider_sales(forms[:2], "123", cutoff)

    def test_xbrl_periods_and_visibility(self):
        def fact(start, end, filed, val):
            return dict(start=start, end=end, filed=filed, val=val)

        rows = [
            fact("2026-07-01", "2026-09-30", "2026-10-31", 12),
            fact("2026-01-01", "2026-09-30", "2026-10-31", 36),
            fact("2026-07-01", "2026-09-30", "2026-12-01", 13),
            fact("2026-07-01", "2026-09-30", "2026-12-09", 999),
        ]
        data_input = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}
        result = data.fact_rows(data_input, datetime.fromisoformat(ASOF).date())
        self.assertEqual(
            [(v["value"], v["period"], v["end"]) for v in result], [(13, "quarter", "2026-09-30")]
        )
        recent = dict(
            form=["8-K", "25-NSE"],
            filingDate=[ASOF, "2026-12-15"],
            primaryDocDescription=["Disclosure", "Delisting"],
            accessionNumber=["100", "101"],
            items=["1.03", ""],
        )
        result = data.filing_rows({"filings": {"recent": recent}}, datetime.fromisoformat(ASOF).date())
        self.assertEqual([(v["form"], v["items"]) for v in result], [("8-K", "1.03")])

    def test_evidence_fallback_and_frozen_hash(self):
        b, m = market_fixture()["US.ANT"]
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)
            day = datetime.now(c.US_TZ).date().isoformat()
            with (
                patch.object(data, "cached_bars", return_value=(b, m)),
                patch.object(data, "quote_summary", side_effect=ValueError("unavailable")),
                patch.object(
                    data, "fetch_news", return_value=([dict(date=day, title="IPO news")], {"rss": "ok"})
                ),
                patch.object(data, "cik_lookup", return_value="0000000001"),
                patch.object(data, "sec_get") as sec,
            ):
                sec.return_value.json.side_effect = [
                    {
                        "filings": {
                            "recent": {"form": ["S-1"], "filingDate": [day], "primaryDocDescription": ["IPO"]}
                        }
                    },
                    {
                        "facts": {
                            "us-gaap": {
                                "CashAndCashEquivalentsAtCarryingValue": {
                                    "units": {"USD": [dict(end=day, filed=day, val=100)]}
                                }
                            }
                        }
                    },
                ]
                p = data.fetch_packet(candidate("US.ANT"), day, path)
                self.assertEqual(p["source_status"]["financials"]["status"], "error")
                self.assertTrue(p["evidence"]["facts"] and p["evidence"]["filings"] and p["evidence"]["news"])
            p = data.save_snapshot(path / "one.json", p)
            self.assertEqual(
                data.load_snapshot(path / "one.json", "US.ANT", day)["snapshot_sha256"], data.digest(p)
            )
            p["evidence"]["news"][0]["title"] = "changed"
            (path / "one.json").write_text(json.dumps(p))
            with self.assertRaises(ValueError):
                data.load_snapshot(path / "one.json", "US.ANT", day)
            with (
                patch.object(data, "cached_bars", return_value=(b, dict(m, instrument_type="ETF"))),
                patch.object(data, "quote_summary", return_value={}),
                patch.object(data, "fetch_news", return_value=([], {"rss": "ok"})),
                patch.object(data, "cik_lookup", side_effect=AssertionError("ETF must skip SEC")),
            ):
                p = data.fetch_packet(candidate("US.BITO"), day, path)
                self.assertTrue(
                    all(
                        p["source_status"][s]["status"] == "skipped_etf"
                        for s in ("earnings", "facts", "filings")
                    )
                )

    def test_schema_grounding_and_retry(self):
        schema = SCHEMAS["fundamental_analyst"]
        p = packet()
        good = dict(fundamental_view="营业利润率为正 [FIN-1]", cited_evidence_ids=["FIN-1"])
        payload = json.dumps(dict(packet=p))
        for bad, err in [
            (dict(good, extra=True), "Additional properties"),
            (dict(good, fundamental_view="未核实 [FIN-999]"), "FIN-999"),
            (dict(good, fundamental_view="无引用"), "缺少证据引用"),
        ]:
            client = LLMClient("codex")
            with patch.object(client, "_invoke", side_effect=[bad, good]) as call:
                self.assertEqual(
                    client.call_structured("system", payload, schema, "fundamental_analyst"), good
                )
                message = client.calls["fundamental_analyst"]["errors"][-1]
                self.assertIn(err, message)
                self.assertIn(message, call.call_args_list[1].args[0])
        with self.assertRaises(ValueError):
            check_grounding(dict(good, fundamental_view="引用 [FIN-1] 与 [SEC-fake]"), p)
        client = LLMClient("gemini")
        with patch.object(client, "_invoke", return_value={}):
            with self.assertRaises(RoleError):
                client.call_structured("", payload, schema, "fundamental_analyst")
        with self.assertRaises(ValidationError):
            Draft202012Validator(SCHEMAS["risk_judge"]).validate(dict(direction="BUY"))

    def test_deepseek_request_and_validation(self):
        role = "fundamental_analyst"
        payload = json.dumps(dict(packet=packet()))
        good = dict(fundamental_view="营业利润率为正 [FIN-1]", cited_evidence_ids=["FIN-1"])
        sdk = MagicMock()
        create = sdk.OpenAI.return_value.__enter__.return_value.chat.completions.create

        def response(output):
            reply = Mock()
            reply.choices = [Mock()]
            reply.choices[0].message.content = json.dumps(output)
            return reply

        env = {"DEEPSEEK_API_KEY": "native-test-key", "OPENAI_API_KEY": "fallback-test-key"}
        with patch.dict(sys.modules, openai=sdk), patch.dict(os.environ, env, clear=True):
            for bad in (dict(good, extra=True), dict(good, cited_evidence_ids=[])):
                with self.subTest(bad=bad):
                    client = LLMClient(backend="deepseek")
                    create.side_effect = [response(bad), response(good)]
                    self.assertEqual(client.call_structured("", payload, SCHEMAS[role], role), good)
                    self.assertEqual(client.calls[role]["attempts"], 2)
                    sdk.OpenAI.assert_called_with(api_key="native-test-key", base_url="https://api.deepseek.com",
                                                  timeout=c.CLI_TIMEOUT, max_retries=0)
                    self.assertEqual(create.call_args.kwargs["model"], "deepseek-flash")
                    self.assertEqual(create.call_args.kwargs["response_format"], {"type": "json_object"})

    def test_deepseek_missing_key(self):
        sdk = MagicMock()
        with patch.dict(sys.modules, openai=sdk), patch.dict(os.environ, {}, clear=True):
            client = LLMClient(backend="deepseek")
            with self.assertRaisesRegex(RoleError, "请设置 DEEPSEEK_API_KEY"):
                client.call_structured("", "{}", {}, "test")
            sdk.OpenAI.assert_not_called()

    def test_openai_compatible_response_format(self):
        sdk = MagicMock()
        create = sdk.OpenAI.return_value.__enter__.return_value.chat.completions.create
        schema = {"type": "object"}
        strict = {"type": "json_schema", "json_schema": {"name": "us_equity_review", "strict": True, "schema": schema}}
        for model, url, expected in (
            ("deepseek-flash", "", {"type": "json_object"}),
            ("custom-model", "https://api.deepseek.com", {"type": "json_object"}),
            ("custom-model", "", strict),
        ):
            with self.subTest(model=model, url=url), patch.dict(sys.modules, openai=sdk), patch.dict(
                os.environ, {"OPENAI_BASE_URL": url}, clear=True
            ):
                LLMClient(backend="openai", model=model)._invoke("", "{}", schema)
                self.assertEqual(create.call_args.kwargs["response_format"], expected)

    def test_mock_judge_for_etf_without_corporate_sources(self):
        p = packet("US.BITO", etf=True)
        for key in ("financials", "earnings", "filings", "insiders", "facts"):
            p["evidence"][key] = []
            p["source_status"][key]["status"] = "skipped_etf"
        payload = dict(packet=p, layer1=evaluate_rules(candidate("US.BITO"), p, ASOF))
        out = LLMClient("mock").call_structured("", json.dumps(payload), SCHEMAS["risk_judge"], "risk_judge")
        self.assertEqual(out["cited_evidence_ids"], ["NEWS-1"])
        self.assertIn("信息缺失", out["key_risks"][0])

    def test_full_runs_and_snapshot_replay(self):
        selected = [candidate(held=True), candidate("US.WATCH")]
        signal = dict(asof=ASOF, mode="us_lightgbm", regime={}, candidates=selected)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            log = root / "shadow.jsonl"
            for depth, n in (("standard", 5), ("fast", 2)):
                result = run(
                    signal,
                    backend="mock",
                    depth=depth,
                    output_dir=root,
                    shadow_log=log,
                    fetcher=lambda q, d: packet(q["symbol"]),
                    reuse_snapshots=None if depth == "standard" else "auto",
                )
                report = json.loads((result / "eval_report.json").read_text())
                trace = (result / "eval_trace.jsonl").read_text().splitlines()
                self.assertEqual(len(trace), 2)
                for stock in report["stocks"]:
                    a = stock["agents"]
                    snap = json.loads((result / stock["snapshot"]).read_text())
                    self.assertEqual(stock["snapshot_sha256"], data.digest(snap))
                    self.assertEqual(a["status"], "ok")
                    self.assertEqual(len(a["roles"]), n)
                    for role, output in a["roles"].items():
                        Draft202012Validator(SCHEMAS[role]).validate(output)
                        check_grounding(output, snap)
                    self.assertEqual(set(a["judge"]["scorecard"]), set(c.INDICATORS))
                    self.assertEqual(stock["gates"][GATE_KEYS[2]]["size"], 0.5)
                md = (result / "eval_report.md").read_text()
                self.assertIn("现有美股持仓诊断", md)
                self.assertIn("量化 Top-K 候选双确认评测", md)
            self.assertEqual(len(log.read_text().splitlines()), 4)


class DualTrackTests(unittest.TestCase):
    def test_macro_inputs_and_sector_map(self):
        from .us_bars import provider_ticker

        self.assertEqual(set(c.US_UNIVERSE), set(c.SECTOR_ETF_MAP))
        self.assertEqual(set(c.SECTOR_ETFS), set(c.SECTOR_ETF_MAP.values()))
        self.assertEqual(c.SECTOR_ETF_MAP["US.NVDA"], "US.SMH")
        self.assertEqual(c.SECTOR_ETF_MAP["US.JPM"], "US.XLF")
        self.assertEqual(provider_ticker("macro.dxy"), "DX-Y.NYB")
        with self.assertRaises(ValueError):
            symbol_code("MACRO.BAD")
        now = datetime.fromisoformat("2026-12-08T18:00:00-05:00")
        chart = dict(
            chart=dict(
                result=[
                    dict(
                        meta=dict(instrumentType="INDEX"),
                        timestamp=[int(now.timestamp())],
                        indicators=dict(quote=[dict(open=[16], high=[18], low=[14], close=[17], volume=[0])]),
                    )
                ]
            )
        )
        bars, _ = parse_chart(chart, now)
        self.assertEqual(list(bars[["close", "raw_close", "volume"]].iloc[0]), [17, 17, 0])
        market = market_fixture()
        for key in [*c.MACRO_TICKERS, "US.SMH"]:
            market[key] = market["US.QQQ"]
        market["US.NVDA"] = market.pop("US.S0")
        panel = quant.build_panel(market, pit_history={})
        last = panel[panel.symbol == "US.NVDA"].iloc[-1]
        sector = market["US.SMH"][0].close
        self.assertAlmostEqual(last.rel_sector_20d, last.ret_20d - (sector.iloc[-1] / sector.iloc[-21] - 1))
        self.assertAlmostEqual(last.tnx_chg_60d, sector.iloc[-1] - sector.iloc[-61])
        self.assertAlmostEqual(
            last.vix_z60, (sector.iloc[-1] - sector.tail(60).mean()) / sector.tail(60).std()
        )

    def test_bulk_requires_benchmarks_and_hundred_equities(self):
        from . import us_bars

        stocks = c.US_UNIVERSE[:100]

        def fetch(symbol, refresh):
            if symbol == "US.FAIL":
                raise RuntimeError("fixture")
            return object(), dict(instrument_type="ETF" if symbol in c.BENCHMARKS else "EQUITY")

        with patch.object(us_bars, "get_bars", side_effect=fetch):
            market = us_bars.load_market([*stocks, *c.BENCHMARKS, "US.FAIL"], allow_errors=True)
            self.assertEqual(len(market), 102)
            for short in ([*stocks, "US.SPY"], [*stocks[1:], *c.BENCHMARKS]):
                with self.assertRaises(RuntimeError):
                    us_bars.load_market(short, allow_errors=True)
            with self.assertRaises(RuntimeError):
                us_bars.load_market(["US.FAIL"])

    def test_ifrs_annual_fallback_and_currency_alignment(self):
        from .pit_fundamentals import align_pit_daily, reconstruct

        def reported(tag, value, unit):
            entry = dict(val=value, start="2023-01-01", end="2023-12-31", filed="2024-03-01")
            return tag, dict(units={unit: [entry]})

        facts = dict(
            [
                reported("Revenue", 120, "EUR"),
                reported("ProfitLossFromOperatingActivities", -24, "EUR"),
                reported("ProfitLoss", -12, "EUR"),
                reported("DilutedEarningsLossPerShare", -2, "EUR/shares"),
            ]
        )
        frame = reconstruct({"facts": {"ifrs-full": facts}})
        self.assertEqual(frame.revenue.iloc[0], 120)
        self.assertEqual(json.loads(frame.period_facts.iloc[0])[0]["end"], "2023-12-31")
        bars = pd.DataFrame({"date": ["2024-03-04", "2024-03-01"], "raw_close": [100, 100]})
        aligned = align_pit_daily(bars, frame)
        self.assertAlmostEqual(aligned.pit_op_margin.iloc[0], -0.2)
        self.assertTrue(aligned.iloc[1].isna().all())
        self.assertTrue(aligned.pit_ep.isna().all())

    def test_sec_ttm_restatement_annual_q4_and_strict_daily_join(self):
        from .pit_fundamentals import align_pit_daily, reconstruct

        facts = {}
        for tag, unit, scale in (
            ("Revenues", "USD", 100),
            ("OperatingIncomeLoss", "USD", 20),
            ("NetIncomeLoss", "USD", 10),
            ("EarningsPerShareDiluted", "USD/shares", 1),
            ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", 10),
        ):
            entries = []
            for i, period in enumerate(pd.period_range("2022Q1", periods=9, freq="Q")):
                start, end = period.start_time.date(), period.end_time.date()
                filed = end + pd.Timedelta(days=30)
                value = scale if unit == "shares" else (1 + i) * scale
                if i in (3, 7):
                    # 只有全年，没有显式 Q4；后三季滚动须从年报还原第四季。
                    start = start.replace(month=1, day=1)
                    value = scale if unit == "shares" else sum(range(i - 2, i + 2)) * scale
                entries.append(dict(start=str(start), end=str(end), filed=str(filed), val=value))
            if tag == "Revenues":
                entries.append(dict(entries[-1], filed="2024-05-15", val=1800))
            facts[tag] = dict(units={unit: entries})
        frame = reconstruct(dict(facts={"us-gaap": facts}))
        dates = pd.to_datetime(["2024-04-30", "2024-05-01", "2024-05-15", "2024-05-16"])
        bars = pd.DataFrame({"raw_close": [100.0] * 4}, index=dates)
        aligned = align_pit_daily(bars, frame)
        # 2023 FY=2600，2024 Q1 TTM=3000，去年同期 TTM=1400。
        self.assertAlmostEqual(aligned.pit_rev_yoy.iloc[0], 2600 / 1000 - 1)
        self.assertAlmostEqual(aligned.pit_rev_yoy.iloc[1], 3000 / 1400 - 1)
        self.assertAlmostEqual(aligned.pit_op_margin.iloc[1], 0.2)
        self.assertAlmostEqual(aligned.pit_net_margin.iloc[1], 0.1)
        self.assertAlmostEqual(aligned.pit_op_margin_chg.iloc[1], 0)
        self.assertAlmostEqual(aligned.pit_ep.iloc[1], 0.3)
        self.assertAlmostEqual(aligned.pit_sp.iloc[1], 3)
        self.assertEqual(aligned.pit_days_since_filing.iloc[1], 1)
        self.assertAlmostEqual(aligned.pit_sp.iloc[2], 3)
        self.assertAlmostEqual(aligned.pit_sp.iloc[3], 3.9)
        self.assertTrue(align_pit_daily(bars, pd.DataFrame()).isna().all().all())

    def test_peer_regressions_and_missing_data(self):
        from .ipo_eval import benchmark

        peers = {}
        for i, g in enumerate([0.1, 0.2, 0.3]):
            for j, m in enumerate([-0.1, 0.1, 0.3]):
                peers[f"S{i}{j}"] = dict(
                    revenueGrowth=g,
                    operatingMargins=m,
                    enterpriseToRevenue=4 * np.exp(g + 2 * m),
                    forwardPE=10 * np.exp(2 * g + m),
                )
        ev, pe = 4 * np.exp(0.4), 10 * np.exp(0.5)
        target = dict(
            revenueGrowth=0.2, operatingMargins=0.1, enterpriseToRevenue=ev * 1.25, forwardPE=pe * 0.5
        )
        all_peers = benchmark("US.ANT", target, peers)["groups"]["all"]
        for key, implied, premium, name in (
            ("enterpriseToRevenue", ev, 25, "ev_sales"),
            ("forwardPE", pe, -50, "forward_pe"),
        ):
            # 多重重复的极端点使 2% 和 98% 分位数正好等于样本两端。
            expanded = {f"{s}{n}": r for s, r in peers.items() for n in range(6)}
            reg = benchmark("US.ANT", target, expanded)["groups"]["all"]["regressions"][key]
            self.assertAlmostEqual(reg["implied_" + name], implied)
            self.assertAlmostEqual(reg[name + "_premium_pct"], premium)
            self.assertAlmostEqual(reg["r2"], 1)
            self.assertEqual(reg["n_peers"], 54)
        self.assertAlmostEqual(all_peers["percentiles"]["revenueGrowth"]["percentile"], 50)
        r = benchmark("US.ANT", dict(target, forwardPE=-1), peers)["groups"]["all"]["regressions"][
            "forwardPE"
        ]
        self.assertIsNone(r["forward_pe_premium_pct"])
        self.assertIsNone(r["actual_forward_pe"])
        self.assertTrue(r["note"])

    def test_event_windows_and_spy_matched_returns(self):
        from .ipo_eval import event_window, historical_study, calendar, short_context

        spy = pd.DataFrame({"close": np.arange(100, 350.0)}, index=pd.bdate_range("2020-01-01", periods=250))
        start = spy.index.searchsorted(spy.index[0] + pd.Timedelta(days=30))
        b = pd.DataFrame({"close": np.arange(20, 180.0)}, index=spy.index[start : start + 160])
        b = b.assign(open=b.close, high=b.close * 1.1, volume=100)
        history = {"US.SPY": spy, "US.ANT": b, "US.SPCX": b.iloc[:159], "US.GE": spy}
        study = historical_study(history)
        self.assertEqual(study["n_historical_ipos"], 1)
        for key, a, z in (("quiet", 15, 35), ("pre_lockup", 100, 125), ("post_lockup", 125, 145)):
            expected = (19 + z) / (19 + a) - (99 + start + z) / (99 + start + a)
            for field in ("median", "mean", "worst"):
                self.assertAlmostEqual(study["windows"][key][field], expected)
            self.assertEqual(study["windows"][key]["win_rate"], 1)
        first = b.index[0].date()
        for low, high in ((25, 40), (165, 195)):
            for off, state in (
                (low - 1, "UPCOMING"),
                (low, "IN_WINDOW"),
                (high, "IN_WINDOW"),
                (high + 1, "PASSED"),
            ):
                self.assertEqual(
                    event_window(first, first + pd.Timedelta(days=off), low, high)["status"], state
                )
        filings = [dict(form="424B4", date=str(first)), dict(form="10-Q", date=str(b.index[20].date()))]
        cal = calendar(b, b.index[-1].date(), filings, [])
        self.assertEqual((cal["trading_days_since_ipo"], cal["post_ipo_earnings_filings"]), (160, 1))
        self.assertEqual(cal["sec_crosscheck"], filings[0])
        self.assertAlmostEqual(short_context(b, spy)["drawdown"], 1 / 1.1 - 1)

    def test_ipo_injection_mock_grounding_and_gates(self):
        day = datetime.now(c.US_TZ).date().isoformat()
        b, meta = market_fixture()["US.ANT"]
        q = candidate("US.ANT", held=True)
        q.update(quant_status="YOUNG_IPO_TRACK", quant_direction="IPO_TRACK", rank=None)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(data, "cached_bars", return_value=(b, meta)),
            patch.object(
                data, "quote_summary", return_value={"financialData": {"revenueGrowth": {"raw": 0.1}}}
            ),
            patch.object(data, "fetch_news", return_value=([], {"rss": "ok"})),
            patch.object(data, "cik_lookup", side_effect=ValueError("fixture")),
        ):
            dest = run(
                dict(asof=day, mode="manual", regime={}, candidates=[q]),
                backend="mock",
                output_dir=tmp,
                shadow_log=None,
                fetcher=lambda stock, asof: data.fetch_packet(stock, asof, Path(tmp)),
            )
            report = json.loads((dest / "eval_report.json").read_text())
            (stock,) = report["stocks"]
            snap = json.loads((dest / stock["snapshot"]).read_text())
            self.assertEqual(stock["snapshot_sha256"], data.digest(snap))
            self.assertTrue(snap["ipo_analysis"])
            self.assertEqual(len(stock["agents"]["roles"]), 5)
            for role, output in stock["agents"]["roles"].items():
                check_grounding(output, snap)
                Draft202012Validator(SCHEMAS[role]).validate(output)
                self.assertTrue(any(ref.startswith("IPO-") for ref in output["cited_evidence_ids"]))
            self.assertEqual(stock["gates"][GATE_KEYS[0]]["decision"], "SKIP")
            self.assertIn("次新", portfolio_action(q, stock["gates"], "PASS", "NEUTRAL"))
            self.assertIn("预警", portfolio_action(q, stock["gates"], "VETO", "SELL"))
            md = (dest / "eval_report.md").read_text()
            self.assertLess(md.index("现有美股持仓诊断"), md.index("次新股专项量化诊断"))
            self.assertLess(md.index("次新股专项量化诊断"), md.index("量化 Top-K 候选双确认评测"))


class ShadowTests(unittest.TestCase):
    def test_spy_alignment_barriers_cohorts(self):
        dates = pd.bdate_range("2026-01-02", periods=62)

        def bars(step):
            return [
                dict(
                    date=str(d.date()),
                    open=100 + i * step,
                    close=100 + i * step + 0.1,
                    high=101 + i * step,
                    low=99 + i * step,
                )
                for i, d in enumerate(dates)
            ]

        b, spy = bars(0.2), bars(0.1)
        origin = "2026-01-01"
        res = outcomes(b, origin, spy)
        for n in (5, 10, 20):
            self.assertAlmostEqual(res["returns"][f"T+{n}"], 0.002 * n)
            self.assertAlmostEqual(res["excess"][f"T+{n}"], 0.001 * n)
        self.assertEqual(res["barrier"], "TIMEOUT")
        self.assertEqual(res["exit_date"], b[59]["date"])
        simultaneous = copy.deepcopy(b)
        simultaneous[0].update(low=80, high=130)
        self.assertEqual(outcomes(simultaneous, origin, spy)["barrier"], "SL")
        self.assertAlmostEqual(outcomes(simultaneous, origin, spy)["returns"]["TB"], -0.15)
        gap = copy.deepcopy(b)
        gap[1].update(open=130, high=135, low=80)
        self.assertAlmostEqual(outcomes(gap, origin, spy)["returns"]["TB"], 0.30)
        self.assertIsNone(outcomes(b[1:], origin, spy)["entry_price"])
        self.assertIsNone(outcomes(b[:5], origin, spy[:5])["returns"]["T+5"])
        self.assertAlmostEqual(spearman([(i, -i) for i in (1, 2, 2, 3, 4, 5)]), -1)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for s, rows in (("US.SPY", spy), ("US.DEMO", b), ("US.SECOND", b)):
                pd.DataFrame(rows).to_csv(root / (s + ".csv"), index=False)
            rec = dict(
                symbol="US.DEMO",
                asof=origin,
                quant_direction="BUY",
                gates=evaluate_gates("BUY", "PASS", "NEUTRAL", 0.9),
                decided_at=dates[0].strftime("%Y-%m-%dT14:29:00+00:00"),
                scorecard={},
            )
            late = dict(rec, symbol="US.SECOND", decided_at=dates[0].strftime("%Y-%m-%dT14:30:00+00:00"))
            (group,) = review([rec, rec, late], root)
            self.assertEqual((group["duplicate"], group["late"], group["n"]), (1, 1, 1))
            m = group["metrics"]["T+20"]
            self.assertAlmostEqual(m["quant"]["mean_excess"], 0.02)
            self.assertAlmostEqual(m[GATE_KEYS[2]]["opportunity_return"], 0.02)
            self.assertAlmostEqual(m[GATE_KEYS[0]]["veto_regret"], 0.04)


class TimestampTests(unittest.TestCase):
    def test_calendar_fork_encoding_and_pending_verification(self):
        import hashlib
        from scripts import timestamp_proof as proof
        digest = hashlib.sha256(b"synthetic manifest").digest()

        def branch(calendar, nonce):
            uri = calendar.encode("ascii")
            payload = bytes([len(uri)]) + uri
            return b"\xf0\x01" + nonce + b"\x08\x00" + proof.PENDING + bytes([len(payload)]) + payload

        branches = [branch(url, nonce) for url, nonce in zip(proof.CALENDARS, [b"A", b"B"])]
        header = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94\x01\x08"
        with patch.object(proof, "post", side_effect=branches) as post:
            detached, statuses = proof.calendar_proof(digest)
            self.assertEqual(detached, header + digest + b"\xff" + b"".join(branches))
            self.assertEqual([c.args[:2] for c in post.call_args_list],
                             [(url + "/digest", digest) for url in proof.CALENDARS])
            self.assertTrue(all(s["status"] == "accepted" for s in statuses.values()))
        leaves = proof.inspect_ots(detached, digest)
        self.assertEqual([s["commitment"] for s in leaves],
                         [hashlib.sha256(digest + n).hexdigest() for n in (b"A", b"B")])
        for damaged in (detached[:-1], detached + b"\x00", b"bad" + detached, header + bytes(32) + branches[0]):
            with self.assertRaises(ValueError):
                proof.inspect_ots(damaged, digest)
        with patch.object(proof, "post", side_effect=[b"<html>error", branches[1]]):
            single, statuses = proof.calendar_proof(digest)
            self.assertEqual(single, header + digest + branches[1])
            self.assertEqual(statuses[proof.CALENDARS[0]]["status"], "failed")

    def test_rfc3161_signed_fields_and_chain_failure(self):
        from scripts import timestamp_proof as proof
        digest = bytes(range(32))
        reply = ("Status: Granted.\nHash Algorithm: sha256\nMessage data:\n"
                 "    0000 - 00 01 02 03 04 05 06 07-08 09 0a 0b 0c 0d 0e 0f   ................\n"
                 "    0010 - 10 11 12 13 14 15 16 17-18 19 1a 1b 1c 1d 1e 1f   ................\n"
                 "Time stamp: Dec  9 17:55:03.1234567 2026 GMT\n")
        self.assertEqual(proof.parse_reply(reply, digest), "2026-12-09T17:55:03.1234567Z")
        for invalid in (reply.replace("Granted.", "Rejected."), reply.replace("sha256", "sha1"),
                        reply.replace("01 02", "00 02"), reply.replace("GMT", "EST")):
            with self.assertRaises(ValueError):
                proof.parse_reply(invalid, digest)
        with patch.object(proof, "openssl", side_effect=[reply.encode(), ValueError("untrusted signer")]) as ssl:
            with self.assertRaisesRegex(ValueError, "untrusted signer"):
                proof.verify_tsr(Path("data"), Path("reply"), digest)
            self.assertIn("-verify", ssl.call_args_list[1].args)

    def test_sealed_log_prefix_and_tamper_detection(self):
        import hashlib
        from scripts.run_cohort import finish_log, log_bytes
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            log = root / "log"
            rows = [{"asof": "2026-12-09", "symbol": "US.DEMO"}]
            prior = b'{"asof":"2026-12-08"}\n'
            sealed = prior + log_bytes(rows)
            later = b'{"asof":"2026-12-10"}\n'
            (root / "cohort_manifest.json").write_text(json.dumps(dict(files={}, shadow_log_bytes=len(sealed),
                                                         shadow_log_sha256=hashlib.sha256(sealed).hexdigest())))
            (root / "eval_trace.jsonl").write_text(json.dumps(dict(shadow_record=rows[0])) + "\n")
            log.write_bytes(sealed + later)
            finish_log(root, log)
            self.assertEqual(log.read_bytes(), sealed + later)
            log.write_bytes(sealed.replace(b"12-08", b"12-07") + later)
            with self.assertRaisesRegex(ValueError, "Conflicting sealed"):
                finish_log(root, log)


class PackagingTests(unittest.TestCase):
    def checkout(self, root):
        source = c.PACKAGE_DIR.parent
        for filename in ("PROTOCOL.md", "trading_eval/fees_us.json", "scripts/freeze_manifest.py",
                         "scripts/run_cohort.py", "scripts/timestamp_proof.py", *(p.relative_to(source) for p in c.PACKAGE_DIR.glob("*.py"))):
            target = root / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / filename, target)
        (root / "shadow_log.jsonl").touch()
        # Child interpreters (including grandchildren) must also be offline.
        guard = root / "guard"
        guard.mkdir()
        (guard / "sitecustomize.py").write_text(
            "import socket\nfrom pathlib import Path\n"
            "def deny(*args, **kwargs):\n"
            "    Path(__file__).with_name('network-attempt').touch()\n"
            "    raise AssertionError('network disabled')\n"
            "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = deny\n"
        )
        return dict(os.environ, PYTHONPATH=str(guard), PYTHONDONTWRITEBYTECODE="1")

    def cli(self, root, env, *args, expect=0):
        result = subprocess.run([sys.executable, *args], cwd=root, env=env, capture_output=True,
                                text=True, timeout=120)
        self.assertEqual(result.returncode, expect, result.stderr[-4000:])
        return result.stdout

    def test_protocol_manifest_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env = self.checkout(root)
            script = "scripts/freeze_manifest.py"
            self.cli(root, env, script, "--write")
            frozen = (root / "protocol_manifest.json").read_bytes()
            manifest = json.loads(frozen)
            paths = {"PROTOCOL.md", "trading_eval/fees_us.json", "scripts/timestamp_proof.py",
                     *(p.relative_to(root).as_posix() for p in (root / "trading_eval").glob("*.py"))}
            self.assertEqual(set(manifest), paths)
            self.assertEqual(list(manifest), sorted(paths))
            self.cli(root, env, script, "--write")
            self.assertEqual((root / "protocol_manifest.json").read_bytes(), frozen)
            self.cli(root, env, script, "--verify")
            extra = root / "trading_eval/extra.py"
            extra.touch()
            self.cli(root, env, script, "--verify", expect=1)
            extra.unlink()
            (root / "trading_eval/fees_us.json").write_text("{}")
            self.cli(root, env, script, "--verify", expect=1)

    def test_mock_cohort_cli_offline(self):
        from scripts.freeze_manifest import sha256
        from trading_eval.review_shadow import next_open
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env = self.checkout(root)
            self.cli(root, env, "scripts/freeze_manifest.py", "--write")
            cache = root / "trading_eval/cache"
            bars = cache / "bars"
            bars.mkdir(parents=True)
            days = pd.bdate_range(end=ASOF, periods=340, name="date")
            rng = np.random.default_rng(123)
            for symbol in (*c.US_UNIVERSE, *c.MARKET_FACTORS):
                close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
                pd.DataFrame(dict(open=close, high=close*1.01, low=close*0.99, close=close,
                                  raw_close=close, volume=10000), index=days).to_csv(bars / f"{symbol}.csv")
                meta = dict(instrument_type="EQUITY" if symbol in c.US_UNIVERSE else "ETF", short_name=symbol)
                (bars / f"{symbol}.meta.json").write_text(json.dumps(meta))
            pit = cache / "pit_gaap"
            pit.mkdir()
            (pit / f"{c.US_UNIVERSE[0]}.csv").write_text(
                "filed,end,pit_rev_yoy,pit_op_margin,pit_op_margin_chg,pit_net_margin,pit_ttm_eps,pit_ttm_rev_per_share\n"
                "2025-01-30,2024-12-31,0.10,0.15,0.02,0.12,3.00,30.00\n"
            )
            args = ("scripts/run_cohort.py", "--backend", "mock", "--model", "offline-model", "--top-k", "2", "--workers", "2",
                    "--skip-bars-refresh", "--skip-pit-refresh", "--no-timestamp")
            output = self.cli(root, env, *args)
            cohort = root / "cohorts" / ASOF
            manifest = json.loads((cohort / "cohort_manifest.json").read_text())
            self.assertEqual(manifest["n_candidates"], 2)
            self.assertEqual(manifest["protocol_manifest_sha256"], sha256(root / "protocol_manifest.json"))
            files = {"signal.json", "signal.md", "eval_report.json", "eval_report.md", "eval_trace.jsonl"}
            self.assertEqual(set(manifest["files"]), files)
            for name in files:
                self.assertEqual(sha256(cohort / name), manifest["files"][name])
                self.assertNotIn(str(root), (cohort / name).read_text())
            decided = datetime.fromisoformat(manifest["decided_at_et"])
            self.assertEqual(decided, datetime.fromisoformat(manifest["decided_at_utc"]))
            self.assertIn("PRE-OPEN" if decided < next_open(ASOF) else "WARNING: LATE", output)
            signal = json.loads((cohort / "signal.json").read_text())
            self.assertEqual(signal["holdings_summary"], [])
            log = root / "shadow_log.jsonl"
            logged = log.read_bytes()
            self.assertEqual(manifest["shadow_log_bytes"], len(logged))
            self.assertEqual(manifest["shadow_log_sha256"], sha256(log))
            self.assertFalse(manifest["timestamp_required"])
            self.assertFalse((cohort / "timestamp_receipt.json").exists())
            rows = [json.loads(line) for line in logged.splitlines()]
            self.assertEqual([r["symbol"] for r in rows], [r["symbol"] for r in signal["candidates"]])
            for label, key in zip(("a", "b"), GATE_KEYS):
                self.assertEqual(manifest[f"gate_{label}_invest_symbols"],
                                 [r["symbol"] for r in rows if r["gates"][key]["decision"] == "INVEST"])
            trace = [json.loads(line) for line in (cohort / "eval_trace.jsonl").read_text().splitlines()]
            report = json.loads((cohort / "eval_report.json").read_text())
            self.assertEqual(report["model"], "offline-model")
            for stock in report["stocks"]:
                self.assertEqual(root / stock["snapshot"], cohort / "eval_trace.jsonl")
            for record, row in zip(trace, rows, strict=True):
                self.assertEqual(record["shadow_record"], row)
                self.assertEqual(record["agents"]["status"], "ok")
                self.assertEqual(len(record["agents"]["roles"]), 5)
                self.assertEqual(data.digest(record["evidence_packet"]), row["snapshot_sha256"])
                self.assertEqual(row["decided_at"], manifest["decided_at_et"])
            self.assertIn("mock", (root / "SHADOW_SCOREBOARD.md").read_text())
            # Simulate interruption after cohort publication but before the final log row.
            log.write_bytes(logged.splitlines(keepends=True)[0])
            self.cli(root, env, *args)
            self.assertEqual(log.read_bytes(), logged)
            self.assertEqual(len(list((root / "cohorts/runs").glob("*/eval_report.json"))), 1)
            self.assertFalse((root / "guard/network-attempt").exists())

    def test_preopen_without_entry_bars(self):
        from trading_eval.review_shadow import next_open
        self.assertEqual(next_open("2026-12-24").isoformat(), "2026-12-28T09:30:00-05:00")
        self.assertEqual(next_open("2027-03-25").isoformat(), "2027-03-29T09:30:00-04:00")
        self.assertEqual(next_open("2027-12-30").isoformat(), "2027-12-31T09:30:00-05:00")
        row = dict(asof="2026-12-09", symbol="US.DEMO", decided_at="2026-12-10T14:30:00+00:00")
        with tempfile.TemporaryDirectory() as temp:
            group, = review([row], Path(temp))
            self.assertEqual((group["n"], group["late"]), (0, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
