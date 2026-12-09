"""美股第一层风控。阈值使用小数比例和自然日，告警保留原始证据引用。"""

import re
from datetime import date

from . import config as c

LEVEL = {"PASS": 0, "WARN": 1, "VETO": 2}


def evaluate_rules(candidate, packet, asof):
    end = date.fromisoformat(packet.get("evidence_asof", asof))
    evidence = packet["evidence"]
    etf = (packet.get("instrument_type") or candidate.get("instrument_type")) == "ETF"
    rules = []

    def recent(source, days):
        return [
            r for r in evidence.get(source, []) if 0 <= (end - date.fromisoformat(r["date"])).days <= days
        ]

    def emit(rule, hits, corporate=False):
        skip = corporate and etf
        if skip:
            hits = []
        rules.append(
            dict(
                rule_id=rule,
                severity=max((v[0] for v in hits), key=LEVEL.get, default="PASS"),
                summary=(
                    "ETF 跳过公司财报/股权规则"
                    if skip
                    else "；".join(dict.fromkeys(v[1] for v in hits)) or "可用证据中未见触发项"
                ),
                evidence_ids=list(dict.fromkeys(v[2] for v in hits if v[2])),
            )
        )

    filings = recent("filings", c.RISK_LOOKBACK_DAYS)
    news = recent("news", c.RISK_LOOKBACK_DAYS)
    # 新闻标题中必须出现发行人名称或独立的股票代码，避免把同篇报道中的同业风险归给该公司。
    ticker = candidate["symbol"][3:]
    name = (candidate.get("name") or "").split(" ")[0]
    names = [ticker] + ([name] if len(name) > 3 else [])
    mentions = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", re.I)
    issuer_news = [r for r in news if mentions.search(r["title"])]
    alerts = []
    for r in filings:
        base_form = r["form"].removesuffix("/A")
        if base_form in ("NT 10-Q", "NT 10-K"):
            due = base_form.removeprefix("NT ")
            nt_date = r.get("filingDate") or r["date"]
            cure = next(
                (
                    f
                    for f in filings
                    if f["form"] == due and nt_date < (f.get("filingDate") or f["date"]) <= end.isoformat()
                ),
                None,
            )
            if cure:
                note = f"近期曾提交延期申报通知，后续已补交正式财报（{due}）"
                alerts.extend([("WARN", note, r["id"]), ("WARN", note, cure["id"])])
            else:
                alerts.append(("VETO", f"提交延期申报通知 {base_form}，正式财报尚未补交", r["id"]))
        items = set(re.findall(r"\d\.\d{2}", r.get("items", "")))
        if "1.03" in items:
            alerts.append(("VETO", "8-K 第 1.03 项披露破产或接管事项", r["id"]))
        elif r["form"] == "25-NSE" or "3.01" in items:
            # 同一发行人的债券也可摘牌。只有文件能定位到本股票时才发出个股红牌。
            desc = r.get("primaryDocDescription", "")
            identified = re.search(r"\b" + re.escape(ticker) + r"\b", desc, re.I)
            equity = re.search(r"common (?:stock|shares)|ordinary shares|depositary shares", desc, re.I)
            if identified and equity:
                alerts.append(("VETO", "SEC 文件指明本股票涉及上市状态变更", r["id"]))
            else:
                alerts.append(("WARN", "发行人披露上市状态事项，所涉证券及对本股票的影响待核实", r["id"]))
    for r in issuer_news:
        if re.search(r"files (?:for )?(?:chapter 11|bankruptcy)|receives delisting notice", r["title"], re.I):
            alerts.append(("VETO", r["title"], r["id"]))
    emit("R01_DELISTING_OR_BANKRUPTCY", alerts)
    alerts = []
    for r in filings + issuer_news:
        title = r["title"]
        if re.search(r"SEC charges|charged with fraud|criminal indictment", title, re.I):
            alerts.append(("VETO", title, r["id"]))
        elif re.search(r"investigation|subpoena|Wells notice|regulatory probe|antitrust probe", title, re.I):
            alerts.append(("WARN", title, r["id"]))
    emit("R02_REGULATORY_OR_INVESTIGATION", alerts)

    earn = evidence.get("earnings", [])
    alerts = []
    for r in earn:
        if r.get("next_earnings"):
            first = date.fromisoformat(r["next_earnings"])
            last = date.fromisoformat(r.get("window_end") or r["next_earnings"])
            if end <= last and (first - end).days <= c.EARNINGS_BLACKOUT_DAYS:
                alerts.append(("VETO", "临近预计财报窗口 " + str(first), r["id"]))
    emit("R03_EARNINGS_BLACKOUT", alerts, True)
    recent_filings = recent("filings", c.OFFERING_WINDOW_DAYS)
    emit(
        "R04_DILUTION_OR_OFFERING",
        [
            ("WARN", r["title"], r["id"])
            for r in recent_filings
            if r["form"].split("/")[0] in ("S-1", "S-3", "424B5")
        ],
        True,
    )

    fin = next(iter(evidence.get("financials", [])), {})
    short = fin.get("shortPercentOfFloat")
    emit(
        "R05_HIGH_SHORT_INTEREST",
        [("VETO" if short >= c.SHORT_VETO else "WARN", f"卖空股数占流通盘 {short:.1%}", fin["id"])]
        if short is not None and short >= c.SHORT_WARN
        else [],
    )

    alerts = []
    margin, cashflow = fin.get("operatingMargins"), fin.get("freeCashflow")
    if margin is not None and margin <= c.MARGIN_DISTRESS and cashflow is not None and cashflow < 0:
        alerts.append(("VETO", f"营业利润率 {margin:.1%} 且自由现金流为负", fin["id"]))
    facts = sorted(evidence.get("facts", []), key=lambda r: r["end"], reverse=True)
    latest = next((r for r in facts if r["metric"] == "net_income"), None)
    if latest and latest["value"] < 0:
        alerts.append(("WARN", "最新披露期间净亏损", latest["id"]))
    emit("R06_FUNDAMENTAL_DISTRESS", alerts, True)
    surprises = [r for r in earn if r.get("surprisePercent") is not None]
    latest = max(surprises, key=lambda r: (r.get("quarter") or "", r["date"]), default={})
    miss = latest.get("surprisePercent")
    emit(
        "R07_RECENT_EARNINGS_MISS",
        [
            (
                "VETO" if miss <= c.EPS_MISS_VETO else "WARN",
                f"最近季度 EPS 低于预期 {abs(miss):.1%}",
                latest["id"],
            )
        ]
        if miss is not None and miss <= c.EPS_MISS_WARN
        else [],
        True,
    )
    sales = [
        r
        for r in recent("insiders", 30)
        if r.get("code", "S") == "S"
        and r.get("owner")
        and r.get("trade_date")
        and 0 <= (end - date.fromisoformat(r["trade_date"])).days <= 30
    ]
    emit(
        "R08_INSIDER_SELLING_CLUSTER",
        [("WARN", "30 日内至少三名不同内部人披露出售", r["id"]) for r in sales]
        if len({r["owner"] for r in sales}) >= c.INSIDER_CLUSTER
        else [],
        True,
    )

    status = packet["source_status"]

    def has(s):
        return status.get(s, {}).get("status") == "ok" and bool(evidence.get(s))

    alerts = []
    for source, desc in (("bars", "日线"), ("news", "新闻")):
        if not has(source):
            alerts.append(("VETO", desc + "信息缺失", None))
    if has("bars") and evidence["bars"][0]["date"] != asof:
        alerts.append(("VETO", "缺少信号日有效交易价格", evidence["bars"][0]["id"]))
    if not etf:
        financial_fields = (
            "revenueGrowth",
            "earningsGrowth",
            "grossMargins",
            "operatingMargins",
            "freeCashflow",
            "totalDebt",
            "returnOnEquity",
        )
        financial_coverage = has("financials") and any(fin.get(k) is not None for k in financial_fields)
        if not (financial_coverage or has("facts")):
            alerts.append(("VETO", "Yahoo 财务及 SEC 财务事实均缺失", None))
        if not has("filings"):
            alerts.append(("VETO", "SEC 申报资料缺失", None))
        for s in ("earnings", "analysts", "insiders"):
            if status.get(s, {}).get("status") in ("error", "historical_unavailable"):
                alerts.append(
                    (
                        "WARN",
                        {"earnings": "财报日历", "analysts": "分析师", "insiders": "内部人交易"}[s]
                        + "信息缺失",
                        None,
                    )
                )
    emit("R09_DATA_INCOMPLETE", alerts)
    return dict(verdict=max((r["severity"] for r in rules), key=LEVEL.get), rules=rules)
