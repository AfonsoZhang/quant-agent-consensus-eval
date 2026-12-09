"""从信号生成冻结证据、多角色裁决及三个共识门的影子决策。"""

import argparse
import fcntl
import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"

from . import config
from .agents import evaluate_agents
from .data_fetch import SOURCE_NAMES, fetch_packet, mock_packet, load_snapshot, save_snapshot
from .gates import GATE_KEYS, evaluate_costwall, evaluate_gates, portfolio_action
from .llm_client import LLMClient
from .signal_loader import add_selection_args, load_signal
from .veto_rules import evaluate_rules


def public_path(path, fallback):
    try:
        return path.resolve().relative_to(config.PACKAGE_DIR.parent).as_posix()
    except ValueError:
        return str(fallback)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def fmt(value, spec=".2f"):
    return format(value, spec) if value is not None else "—"


def usd(value):
    return "未知" if value is None else f"${value:,.2f}"


def summary_lines(report):
    account = report["account"]
    lines = [
        f"# 美股持仓与量化候选评审 · {report['asof']}",
        "",
        f"后端 {report['backend']}，评审深度 {report['depth']}，共 {len(report['stocks'])} 只。",
    ]
    lines += [
        "",
        f"美股持仓市值 {usd(account['position_value_usd'])} / 可用美金 {usd(account['cash_usd'])} / "
        f"往返费率红线 {report['max_rt_fee_pct']:.2%}",
        f"{report['ticket_basis']}，每只测算预算 {usd(report['ticket_usd'])}。",
    ]
    if report["backend"] == "mock":
        lines += ["", "**模拟评审**　方向、置信度和操作文案用于验证流程。"]
    if report["stocks"]:
        lines += [
            "",
            f"量化信号取 {report['asof']} 收盘。证据冻结于美东时间 {report['stocks'][0]['fetched_at'][:16]} 起。",
        ]
    for title, selected in (
        ("现有美股持仓诊断", [s for s in report["stocks"] if s["quant"]["is_held"]]),
        ("量化 Top-K 候选双确认评测", [s for s in report["stocks"] if s["quant"]["is_top_candidate"]]),
        (
            "其他观察与手动指定标的",
            [s for s in report["stocks"] if not s["quant"]["is_held"] and not s["quant"]["is_top_candidate"]],
        ),
    ):
        if title == "量化 Top-K 候选双确认评测":
            young = [s for s in report["stocks"] if s["quant"]["quant_status"] == "YOUNG_IPO_TRACK"]
            if young:
                lines += ["", "## 次新股专项量化诊断（横截面估值对标 + IPO 事件窗口）", ""]
                for stock in young:
                    lines += ["### " + stock["quant"]["symbol"], ""]
                    entries = [
                        f"- {text} [{ref}]"
                        for ref, text in stock["evidence_titles"].items()
                        if ref.startswith("IPO-")
                    ]
                    lines += entries or ["次新专项数据缺失。"]
                    lines.append("")
        lines += ["", "## " + title, ""]
        if not selected:
            lines.append("本次无对应标的。")
            continue
        lines += [
            "|股票|排名|量化状态 / 方向|风控|评审方向 / 置信度|A 严格|B 否决|C 仓位|建议股数|往返费率|费率门禁|组合操作|",
            "|---|---:|---|---|---|---|---|---|---:|---:|---|---|",
        ]
        for stock in selected:
            q, judge, g = stock["quant"], stock["agents"]["judge"] or {}, stock["gates"]
            values = [
                q["symbol"],
                q["rank"] or "—",
                q["quant_status"] + " / " + q["quant_direction"],
                stock["layer1"]["verdict"],
                judge.get("direction", "评审失败") + " / " + fmt(judge.get("confidence"), ".0%"),
                *(g[k]["decision"] for k in GATE_KEYS),
                stock["costwall"]["shares"],
                fmt(stock["costwall"]["rt_fee_pct"], ".2%"),
                "通过" if stock["costwall"]["pass"] else stock["costwall"]["reason"],
                stock["portfolio_action"],
            ]
            lines.append("|" + "|".join(map(cell, values)) + "|")
    return lines


def markdown(report):
    lines = summary_lines(report)
    for stock in report["stocks"]:
        q, agents = stock["quant"], stock["agents"]
        roles, j = agents["roles"], agents["judge"] or {}
        lines += [
            "",
            f"## {q['symbol']} {q['name'] or ''}",
            "",
            " · ".join(
                f"{label} {fmt(j.get('scorecard', {}).get(k), 'g')}" for k, label in config.INDICATORS.items()
            ),
            "",
        ]
        for role, key, label in (
            ("bull_researcher", "bull_thesis", "多头论点"),
            ("bear_researcher", "bear_thesis", "空头论点"),
        ):
            view = roles.get(role, roles.get("dual_analyst_debate", {}))
            lines.append(f"- **{label}**　{view.get(key, '未完成')}")
        lines += [
            f"- **裁决**　{j.get('judge_summary', '评审未完成')}　综合 {fmt(j.get('composite_score'))}"
            f" / 5，多空分歧 {fmt(j.get('bull_bear_divergence'), '.0%')}。",
            f"- **共识门**　{stock['gates']['reason']}",
        ]
        for key, label in (("key_risks", "风险"), ("key_catalysts", "催化")):
            if j.get(key):
                lines.append(f"- **{label}**　" + "；".join(j[key]))
        alerts = [r for r in stock["layer1"]["rules"] if r["severity"] != "PASS"]
        lines.append(
            "- **第一层告警**　"
            + ("；".join(f"{r['rule_id']} {r['severity']} {r['summary']}" for r in alerts) or "未触发")
        )
        missing = [
            f"{SOURCE_NAMES[s]}（{'抓取失败' if v['status'] == 'error' else '无当期条目'}）"
            for s, v in stock["source_status"].items()
            if v["status"] not in ("ok", "skipped_etf")
        ]
        if missing:
            lines.append("- **信息缺失**　" + "、".join(missing))
        ids = {ref for output in roles.values() for ref in output["cited_evidence_ids"]}
        ids.update(ref for r in alerts for ref in r["evidence_ids"])
        lines += ["", "**引用证据**", ""]
        lines += [f"- [{ref}] {stock['evidence_titles'][ref]}" for ref in sorted(ids)] or ["暂无可引用条目。"]
    return "\n".join(lines) + "\n"


def reuse_directory(reuse, root, signal):
    if reuse is None:
        return None
    if reuse != "auto":
        path = Path(reuse)
        return path / "snapshots" if (path / "snapshots").is_dir() else path
    for path in sorted(Path(root).glob("*/snapshots"), reverse=True):
        if not all((path / (q["symbol"] + ".json")).is_file() for q in signal["candidates"]):
            continue
        report = path.parent / "eval_report.json"
        if report.exists() and json.loads(report.read_text(encoding="utf-8"))["asof"] == signal["asof"]:
            return path
    raise ValueError("找不到同时覆盖该日期和全部候选的快照目录")


def run(
    signal,
    *,
    backend=config.DEFAULT_BACKEND,
    model=None,
    effort=config.DEFAULT_EFFORT,
    depth="standard",
    workers=3,
    output_dir=config.RUNS_DIR,
    reuse_snapshots=None,
    shadow_log=config.SHADOW_LOG_PATH,
    fetcher=None,
    cash_usd=None,
    ticket_usd=None,
    max_rt_fee_pct=config.MAX_ROUND_TRIP_FEE_PCT,
):
    if workers < 1:
        raise ValueError("workers 须为正整数")
    account = config.account_summary(signal.get("account"), cash_usd)
    if ticket_usd is not None and (not math.isfinite(ticket_usd) or ticket_usd < 0):
        raise ValueError("单票预算必须为非负有限数值")
    if not math.isfinite(max_rt_fee_pct) or max_rt_fee_pct < 0:
        raise ValueError("往返费率红线必须为非负有限数值")
    if fetcher is None:
        fetcher = mock_packet if backend == "mock" else fetch_packet
    source = reuse_directory(reuse_snapshots, output_dir, signal)
    now = datetime.now(config.US_TZ)
    run_id = now.strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:8]
    dest = Path(output_dir) / run_id
    snapshots = dest / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=False)
    asof = signal["asof"]

    def process(q):
        start = time.monotonic()
        filename = q["symbol"] + ".json"
        packet = (
            load_snapshot(source / filename, q["symbol"], asof) if source is not None else fetcher(q, asof)
        )
        packet = save_snapshot(snapshots / filename, packet)
        if "ipo_analysis" in packet:
            q = dict(q, quant_status="YOUNG_IPO_TRACK", quant_direction="IPO_TRACK", rank=None,
                     pred_score=None, vol_20d=None, dd_60d=None, is_top_candidate=False)
        fetched = time.monotonic()
        layer1 = evaluate_rules(q, packet, asof)
        client = LLMClient(backend, model, effort)
        agent = evaluate_agents(client, q, packet, layer1, signal["regime"], depth)
        j = agent["judge"]
        if j:
            gates = evaluate_gates(q["quant_direction"], layer1["verdict"], j["direction"], j["confidence"])
        else:
            gates = dict(
                agreement_status="EVALUATION_ERROR",
                reason="评审失败，三个门均暂停",
                **{key: dict(decision="SKIP", size=0.0) for key in GATE_KEYS},
            )
        action = portfolio_action(q, gates, layer1["verdict"], j["direction"] if j else None)
        return dict(
            raw_close=next(
                (r.get("raw_close") for r in packet["evidence"].get("bars", []) if r.get("date") == asof),
                None,
            ),
            quant=q,
            portfolio_action=action,
            snapshot_sha256=packet["snapshot_sha256"],
            snapshot=public_path(snapshots / filename, Path("snapshots") / filename),
            source_status=packet["source_status"],
            fetched_at=packet.get("fetched_at", asof),
            layer1=layer1,
            agents=agent,
            gates=gates,
            evidence_titles={
                r["id"]: f"{r['date']} {r['title']}" for rows in packet["evidence"].values() for r in rows
            },
            timings=dict(
                snapshot_seconds=round(fetched - start, 4), total_seconds=round(time.monotonic() - start, 4)
            ),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        stocks = list(pool.map(process, signal["candidates"]))
    invest_count = sum(s["gates"][GATE_KEYS[0]]["decision"] == "INVEST" for s in stocks)
    if ticket_usd is not None:
        basis = "使用指定的单票预算"
    else:
        cash = account["cash_usd"]
        ticket_usd = cash / max(invest_count, 1) if cash is not None else None
        basis = (
            f"可用美金按 {invest_count} 只 Gate A 通过标的均分"
            if invest_count
            else "Gate A 通过数为 0，各标的按全部可用美金独立测算，仅供参考"
        )
    items = json.loads(config.FEES.read_text())["US"]["items"]
    for stock in stocks:
        wall = evaluate_costwall(stock.pop("raw_close"), ticket_usd, max_rt_fee_pct, items=items)
        stock["costwall"] = wall
        if not wall["pass"] and stock["gates"][GATE_KEYS[0]]["decision"] == "INVEST":
            stock["portfolio_action"] += "。实盘可执行性：" + wall["reason"]
    model_name = LLMClient(backend, model, effort).model or ("mock" if backend == "mock" else "cli-default")
    meta = dict(
        run_id=run_id,
        asof=asof,
        mode=signal["mode"],
        backend=backend,
        model=model_name,
        effort=effort if backend == "codex" else None,
        depth=depth,
    )
    decided_at = datetime.now(config.US_TZ).isoformat()
    for stock in stocks:
        stock["decided_at"] = decided_at
    report = dict(
        **meta,
        regime=signal["regime"],
        account=account,
        ticket_usd=ticket_usd,
        ticket_basis=basis,
        max_rt_fee_pct=max_rt_fee_pct,
        stocks=stocks,
    )
    (dest / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (dest / "eval_report.md").write_text(markdown(report), encoding="utf-8")
    with (dest / "eval_trace.jsonl").open("x", encoding="utf-8") as stream:
        for stock in stocks:
            stream.write(dump(dict(**meta, regime=signal["regime"], **stock)) + "\n")
    if shadow_log is not None:
        Path(shadow_log).parent.mkdir(parents=True, exist_ok=True)
        with Path(shadow_log).open("a", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            for s in stocks:
                q, j = s["quant"], s["agents"]["judge"] or {}
                row = dict(
                    **meta,
                    symbol=q["symbol"],
                    rank=q["rank"],
                    pred_score=q["pred_score"],
                    quant_direction=q["quant_direction"],
                    portfolio_action=s["portfolio_action"],
                    quant_status=q["quant_status"],
                    is_held=q["is_held"],
                    is_watched=q["is_watched"],
                    decided_at=s["decided_at"],
                    snapshot_sha256=s["snapshot_sha256"],
                    evaluation_status=s["agents"]["status"],
                    layer1=s["layer1"]["verdict"],
                    direction=j.get("direction"),
                    confidence=j.get("confidence"),
                    scorecard=j.get("scorecard", {}),
                    composite_score=j.get("composite_score"),
                    gates=s["gates"],
                )
                stream.write(dump(row) + "\n")
            stream.flush()
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_args(parser)
    parser.add_argument("--backend", choices=config.BACKENDS, default=config.DEFAULT_BACKEND)
    parser.add_argument("--us-cash", dest="cash_usd", type=float, help="覆盖信号中的可用美元现金")
    parser.add_argument("--ticket-usd", type=float, help="每个标的的测算预算（美元）")
    parser.add_argument(
        "--max-rt-fee-pct",
        type=float,
        default=config.MAX_ROUND_TRIP_FEE_PCT,
        help="往返费用/成交额比例，如 0.006 表示 0.60%%",
    )
    parser.add_argument("--model")
    parser.add_argument("--effort", default=config.DEFAULT_EFFORT)
    parser.add_argument("--depth", choices=["standard", "fast"], default="standard")
    parser.add_argument("--workers", type=int, default=3, help="同时评审的股票数")
    parser.add_argument("--output-dir", type=Path, default=config.RUNS_DIR, help="各次运行的父目录")
    parser.add_argument(
        "--reuse-snapshots",
        nargs="?",
        const="auto",
        metavar="DIR",
        help="指定运行或快照目录，省略 DIR 则从输出目录选最近的匹配运行",
    )
    parser.add_argument("--shadow-log", type=Path, default=config.SHADOW_LOG_PATH)
    parser.add_argument("--no-shadow-log", action="store_true")
    args = parser.parse_args()
    signal = load_signal(args.signal, args.symbols, args.top_n, args.include_held)
    dest = run(
        signal,
        backend=args.backend,
        model=args.model,
        effort=args.effort,
        depth=args.depth,
        workers=args.workers,
        cash_usd=args.cash_usd,
        ticket_usd=args.ticket_usd,
        max_rt_fee_pct=args.max_rt_fee_pct,
        output_dir=args.output_dir,
        reuse_snapshots=args.reuse_snapshots,
        shadow_log=None if args.no_shadow_log else args.shadow_log,
    )
    results = json.loads((dest / "eval_report.json").read_text(encoding="utf-8"))
    print("\n".join(summary_lines(results)))
    print(public_path(dest / "eval_report.md", Path(dest.name) / "eval_report.md"))
    return int(any(s["agents"]["status"] == "error" for s in results["stocks"]))


if __name__ == "__main__":
    raise SystemExit(main())
