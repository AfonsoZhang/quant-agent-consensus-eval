"""冻结美股评审时点的本地日线、Yahoo 与 SEC EDGAR 证据。"""

import hashlib
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock, local

import requests

from . import config
from .us_bars import HEADERS, cached_bars, get_bars, provider_ticker, symbol_code, write_atomic

SOURCE_NAMES = dict(
    bars="日线",
    financials="Yahoo 财务",
    earnings="财报日历与历史",
    analysts="分析师共识",
    filings="SEC 文件",
    facts="SEC XBRL",
    news="新闻",
    insiders="内部人交易明细",
    ipo="次新专项量化",
)
PREFIX = dict(
    bars="BAR",
    financials="FIN",
    earnings="EARN",
    analysts="ANALYST",
    filings="SEC",
    facts="FIN",
    news="NEWS",
    insiders="SEC",
    ipo="IPO",
)
SEC_AGENT = {
    "User-Agent": os.getenv("SEC_USER_AGENT", "QuantAgentConsensusEval/1.0 (open-research@example.org)"),
    "Accept-Encoding": "gzip, deflate",
}
SEC_LOCK, MAP_LOCK = Lock(), Lock()
_last_request = 0.0
MODULES = (
    "financialData,defaultKeyStatistics,calendarEvents,recommendationTrend,upgradeDowngradeHistory,"
    "earningsHistory,assetProfile,summaryDetail"
)
FACT_TAGS = dict(
    revenue=("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    net_income=("NetIncomeLoss",),
    operating_income=("OperatingIncomeLoss",),
    diluted_eps=("EarningsPerShareDiluted",),
    cash=("CashAndCashEquivalentsAtCarryingValue",),
)


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def sec_get(url, **kwargs):
    global _last_request
    delays = (0, 0.8, 1.8)
    for attempt, delay in enumerate(delays, 1):
        if delay:
            time.sleep(delay)
        try:
            with SEC_LOCK:
                time.sleep(max(0.0, 0.22 - (time.monotonic() - _last_request)))
                _last_request = time.monotonic()
            response = requests.get(url, headers=SEC_AGENT, timeout=(6, 20), **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == len(delays):
                raise
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < len(delays):
            response.close()
            continue
        response.raise_for_status()
        return response


def cik_lookup(ticker):
    path = config.CACHE_DIR / "sec_tickers.json"
    with MAP_LOCK:
        cache = json.loads(path.read_text()) if path.exists() else {}
        if time.time() - cache.get("refreshed", 0) < 7 * 86400:
            if ticker in cache["mapping"]:
                return cache["mapping"][ticker]
        else:
            try:
                data = sec_get("https://www.sec.gov/files/company_tickers.json").json()
                mapping = {v["ticker"]: str(v["cik_str"]).zfill(10) for v in data.values()}
            except requests.RequestException:
                mapping = {}
            cache = dict(refreshed=time.time(), mapping=mapping)
        if ticker not in cache["mapping"]:
            hits = sec_get("https://efts.sec.gov/LATEST/search-index", params={"keysTyped": ticker}).json()
            for hit in hits["hits"]["hits"]:
                tickers = re.split(r"[,\s]+", hit["_source"].get("tickers", "").upper())
                if ticker in tickers:
                    cache["mapping"][ticker] = hit["_id"].zfill(10)
                    break
        if ticker not in cache["mapping"]:
            raise ValueError("SEC 未找到精确匹配的 ticker")
        write_atomic(path, json.dumps(cache))
        return cache["mapping"][ticker]


def raw(v):
    return v.get("raw") if isinstance(v, dict) else v


def iso_epoch(value):
    return datetime.fromtimestamp(value, config.US_TZ).date().isoformat()


_yahoo = local()


def quote_summary(ticker, etf=False, modules=None):
    # 每个工作线程复用自己的 cookie/crumb；鉴权过期时重新获取。
    for attempt in range(2):
        if not getattr(_yahoo, "session", None):
            session = requests.Session()
            session.headers.update(HEADERS)
            try:
                session.get("https://fc.yahoo.com", timeout=8)
                resp = session.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=8)
                resp.raise_for_status()
            except requests.RequestException:
                session.close()
                raise
            _yahoo.session, _yahoo.crumb = session, resp.text.strip()
        resp = _yahoo.session.get(
            f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}",
            params=dict(
                modules=modules or ("summaryDetail,defaultKeyStatistics" if etf else MODULES),
                crumb=_yahoo.crumb,
            ),
            timeout=12,
        )
        if resp.status_code in (401, 403, 429) and attempt == 0:
            _yahoo.session.close()
            _yahoo.session = None
            time.sleep(1)
            continue
        resp.raise_for_status()
        result = resp.json()["quoteSummary"]["result"]
        if not result:
            raise ValueError("Yahoo quoteSummary 无数据")
        return result[0]


def quote_rows(summary, stamp):
    data = {}
    for mod in ("assetProfile", "summaryDetail", "defaultKeyStatistics", "financialData"):
        data.update(summary.get(mod, {}))
    keys = (
        "currentPrice targetMeanPrice recommendationKey revenueGrowth earningsGrowth grossMargins "
        "operatingMargins returnOnEquity freeCashflow totalDebt debtToEquity forwardPE trailingPE "
        "enterpriseToRevenue pegRatio trailingPegRatio shortPercentOfFloat beta sector industry"
    ).split()
    values = {k: raw(data[k]) for k in keys if data.get(k) is not None and raw(data[k]) is not None}
    if data.get("longBusinessSummary"):
        values["business_summary"] = data["longBusinessSummary"][:900]
    fin = [dict(title="Yahoo 财务与估值快照", date=stamp, **values)] if values else []
    earn, analyst = [], []
    dates = summary.get("calendarEvents", {}).get("earnings", {}).get("earningsDate", [])
    if dates:
        dates = sorted(iso_epoch(raw(d)) for d in dates if raw(d))
        if dates:
            earn.append(
                dict(title="预计财报日期窗口", date=stamp, next_earnings=dates[0], window_end=dates[-1])
            )
    for r in summary.get("earningsHistory", {}).get("history", [])[-4:]:
        values = {k: raw(r.get(k)) for k in ("epsActual", "epsEstimate", "surprisePercent")}
        if any(v is not None for v in values.values()):
            earn.append(
                dict(
                    title="季度 EPS 与预期",
                    date=stamp,
                    quarter=r.get("quarter", {}).get("fmt"),
                    period=r.get("period"),
                    **values,
                )
            )
    for r in summary.get("recommendationTrend", {}).get("trend", [])[:4]:
        analyst.append(
            dict(
                title="华尔街评级分布",
                date=stamp,
                **{k: raw(r.get(k)) for k in ("period", "strongBuy", "buy", "hold", "sell", "strongSell")},
            )
        )
    for r in summary.get("upgradeDowngradeHistory", {}).get("history", [])[:8]:
        analyst.append(
            dict(
                title="分析师评级变更",
                date=iso_epoch(r["epochGradeDate"]),
                **{k: r.get(k) for k in ("firm", "fromGrade", "toGrade", "action")},
            )
        )
    return dict(financials=fin, earnings=earn, analysts=analyst)


def filing_rows(data, cutoff):
    recent = data["filings"]["recent"]
    output = []
    for i, form in enumerate(recent["form"]):
        base = form.removesuffix("/A")
        if base not in (
            "10-K",
            "10-Q",
            "8-K",
            "S-1",
            "S-3",
            "424B4",
            "424B5",
            "4",
            "SC 13D",
            "SC 13G",
            "SCHEDULE 13D",
            "SCHEDULE 13G",
            "NT 10-K",
            "NT 10-Q",
            "25-NSE",
            "20-F",
            "6-K",
        ):
            continue
        row = {
            k: recent[k][i]
            for k in (
                "filingDate",
                "reportDate",
                "primaryDocDescription",
                "accessionNumber",
                "primaryDocument",
                "items",
                "acceptanceDateTime",
            )
            if k in recent
        }
        if not str(cutoff - timedelta(days=365)) <= row["filingDate"] <= str(cutoff):
            continue
        output.append(
            dict(form=form, date=row["filingDate"], title=f"SEC {form} {row['primaryDocDescription']}", **row)
        )
    # 高频 Form 4 不应挤走财报、增发或退市材料。
    grouped = {}
    for r in sorted(output, key=lambda r: r["date"], reverse=True):
        grouped.setdefault(r["form"], []).append(r)
    return sorted(
        (r for group in grouped.values() for r in group[:12]), key=lambda r: r["date"], reverse=True
    )


def fact_rows(data, cutoff):
    gaap = data["facts"].get("us-gaap", {})
    rows = []
    for metric, tags in FACT_TAGS.items():
        unit = "USD/shares" if metric == "diluted_eps" else "USD"
        periods = {}
        for tag in tags:
            for r in gaap.get(tag, {}).get("units", {}).get(unit, []):
                if r["filed"] > str(cutoff) or r["end"] > str(cutoff) or number(r["val"]) is None:
                    continue
                duration = (
                    (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days
                    if "start" in r
                    else 0
                )
                if metric != "cash" and not (70 <= duration <= 105 or 335 <= duration <= 385):
                    continue
                key = (r["end"], "annual" if duration > 300 else "quarter" if duration else "instant")
                if key in periods and periods[key]["filed"] >= r["filed"]:
                    continue
                periods[key] = dict(
                    title=f"SEC GAAP {metric}",
                    date=r["filed"],
                    metric=metric,
                    tag=tag,
                    unit=unit,
                    period=key[1],
                    start=r.get("start"),
                    end=r["end"],
                    filed=r["filed"],
                    value=r["val"],
                    accessionNumber=r.get("accn"),
                )
        rows.extend(sorted(periods.values(), key=lambda r: (r["end"], r["filed"]), reverse=True)[:4])
    return rows


def ownership_transactions(xml, filing):
    root = ET.fromstring(xml)
    for elem in root.iter():
        elem.tag = elem.tag.rsplit("}", 1)[-1]
    if root.tag != "ownershipDocument":
        raise ValueError("未收到 Form 4 ownershipDocument")
    owner = root.find("reportingOwner")
    if owner is None:
        raise ValueError("Form 4 缺少 reportingOwner")
    name = owner.findtext("reportingOwnerId/rptOwnerName")
    owner_cik = owner.findtext("reportingOwnerId/rptOwnerCik")
    groups = {}
    for tx in root.findall(".//nonDerivativeTransaction"):
        code = tx.findtext("transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        shares = number(tx.findtext("transactionAmounts/transactionShares/value"))
        price = number(tx.findtext("transactionAmounts/transactionPricePerShare/value"))
        value = shares * price if shares is not None and price is not None else None
        trade_date = tx.findtext("transactionDate/value")
        if trade_date:
            trade_date = date.fromisoformat(trade_date.strip()).isoformat()
        groups.setdefault(code, []).append((trade_date, shares, value))

    rows = []
    for code, trades in groups.items():
        dates, quantities, amounts = zip(*trades)
        trade_dates = sorted({d for d in dates if d})
        # 缺价或缺股数时保留交易证据，避免把部分金额报成整份申报的总额。
        shares = math.fsum(quantities) if None not in quantities else None
        value = math.fsum(amounts) if None not in amounts else None
        side = "出售" if code == "S" else "买入"
        rows.append(
            dict(
                title=f"Form 4 内部人{side} {name or owner_cik or ''}".strip(),
                owner=owner_cik,
                owner_name=name,
                officer_title=owner.findtext("reportingOwnerRelationship/officerTitle"),
                code=code,
                trade_date=trade_dates[-1] if trade_dates else None,
                trade_dates=trade_dates,
                shares=shares,
                avg_price_usd=value / shares if shares and value is not None else None,
                value_usd=value,
                is_10b5_1=root.findtext("aff10b5One", "").strip() == "1",
                date=filing["date"],
                accessionNumber=filing["accessionNumber"],
            )
        )
    return rows


def insider_sales(filings, cik, cutoff, *, failed_filings=None):
    forms = sorted(
        (r for r in filings if r["form"] == "4" and 0 <= (cutoff - date.fromisoformat(r["date"])).days <= 30),
        key=lambda r: (r["date"], r["accessionNumber"]),
        reverse=True,
    )[:10]
    rows, failures = [], []
    for filing in forms:
        accession = filing["accessionNumber"]
        try:
            doc = filing["primaryDocument"].rsplit("/", 1)[-1]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{doc}"
            rows.extend(ownership_transactions(sec_get(url).content, filing))
        except (requests.RequestException, ET.ParseError, ValueError, KeyError) as exc:
            failures.append(dict(accessionNumber=accession, error=type(exc).__name__))
    if failed_filings is not None:
        failed_filings.extend(failures)
    if failures and len(failures) == len(forms):
        raise ValueError(f"{len(forms)} 份 Form 4 明细均失败：{failures[0]['error']}")
    return rows


def fetch_news(ticker, cutoff):
    rows, attempts = [], {}
    for source in ("search", "rss"):
        try:
            if source == "search":
                r = requests.get(
                    "https://query1.finance.yahoo.com/v1/finance/search",
                    params=dict(q=ticker, newsCount=10),
                    headers=HEADERS,
                    timeout=10,
                )
                r.raise_for_status()
                found = [
                    dict(
                        title=n["title"],
                        date=iso_epoch(n["providerPublishTime"]),
                        url=n.get("link"),
                        publisher=n.get("publisher"),
                    )
                    for n in r.json()["news"]
                    if not n.get("relatedTickers") or ticker in n["relatedTickers"]
                ]
            else:
                r = requests.get(
                    "https://feeds.finance.yahoo.com/rss/2.0/headline",
                    params=dict(s=ticker, region="US", lang="en-US"),
                    headers=HEADERS,
                    timeout=10,
                )
                r.raise_for_status()
                found = [
                    dict(
                        title=n.findtext("title"),
                        date=str(
                            parsedate_to_datetime(n.findtext("pubDate")).astimezone(config.US_TZ).date()
                        ),
                        url=n.findtext("link"),
                        publisher="Yahoo RSS",
                    )
                    for n in ET.fromstring(r.content).findall(".//item")
                ]
            rows.extend(found)
            attempts[source] = "ok"
        except (ValueError, requests.RequestException, LookupError, TypeError, ET.ParseError) as e:
            attempts[source] = type(e).__name__
    unique = {}
    for r in rows:
        if r["title"] and str(cutoff - timedelta(days=90)) <= r["date"] <= str(cutoff):
            unique.setdefault(" ".join(r["title"].casefold().split()), r)
    return sorted(unique.values(), key=lambda r: r["date"], reverse=True)[:15], attempts


def mock_packet(candidate, asof):
    """Build a local-only evidence packet. Missing sources stay explicitly unavailable."""
    symbol = symbol_code(candidate["symbol"])
    bars, meta = cached_bars(symbol)
    hist = bars.loc[:asof]
    evidence = {name: [] for name in SOURCE_NAMES}
    if not hist.empty:
        bar = hist.iloc[-1]
        evidence["bars"] = [dict(id="BAR-1", date=str(hist.index[-1].date()), title="Cached close",
                                 close=bar.close, raw_close=bar.raw_close, history_bars=len(hist))]
    return dict(symbol=symbol, asof=asof, instrument_type=meta["instrument_type"],
                fetched_at=datetime.now(config.US_TZ).isoformat(), evidence=evidence,
                source_status={k: dict(status="ok" if rows else "offline_mock", count=len(rows))
                               for k, rows in evidence.items()})


def fetch_packet(candidate, asof, bars_dir=config.BARS_DIR):
    symbol = symbol_code(candidate["symbol"])
    ticker = provider_ticker(symbol)
    now = datetime.now(config.US_TZ)
    signal_day = date.fromisoformat(asof)
    # 最新已收盘信号可以使用决策时已发布的盘前资料。回看旧信号时禁用无历史版本的 Yahoo 快照。
    live = signal_day == now.date()
    if not live and 0 < (now.date() - signal_day).days <= 5:
        try:
            benchmark, _ = cached_bars("US.SPY", bars_dir)
            live = signal_day == benchmark.index[-1].date()
        except (OSError, ValueError, IndexError):
            pass
    cutoff = now.date() if live else signal_day
    evidence, status = {}, {}

    def store(source, rows, state=None, error=None):
        out = {}
        for r in rows:
            key = json.dumps([symbol, source, r], sort_keys=True, ensure_ascii=False)
            ref = PREFIX[source] + "-" + str(int(hashlib.sha256(key.encode()).hexdigest()[:14], 16))
            out[ref] = dict(r, id=ref)
        evidence[source] = list(out.values())
        status[source] = dict(status=state or ("ok" if out else "empty"), count=len(out), error=error)

    hist = None
    ipo_filings = None
    kind = candidate.get("instrument_type")
    try:
        try:
            bars, meta = cached_bars(symbol, bars_dir)
        except FileNotFoundError:
            bars, meta = get_bars(symbol, directory=bars_dir)
        kind = meta["instrument_type"]
        hist = bars.loc[:asof]
        b = hist.iloc[-1]
        store(
            "bars",
            [
                dict(
                    title="复权日线收盘",
                    date=str(hist.index[-1].date()),
                    history_bars=len(hist),
                    close=b.close,
                    raw_close=b.raw_close,
                    volume=number(b.volume),
                )
            ],
        )
    except (OSError, ValueError, RuntimeError, IndexError, KeyError) as e:
        store("bars", [], "error", type(e).__name__)
    etf = kind == "ETF"
    young = not etf and (
        candidate.get("quant_status") == "YOUNG_IPO_TRACK"
        or (kind == "EQUITY" and hist is not None and 0 < len(hist) < config.MIN_MATURE_BARS)
    )
    try:
        q = quote_rows(quote_summary(ticker, etf), str(cutoff)) if live else {}
        for s in ("financials", "earnings", "analysts"):
            if etf and s == "earnings":
                store(s, [], "skipped_etf")
            else:
                store(s, q.get(s, []), None if live else "historical_unavailable")
    except (requests.RequestException, LookupError, ValueError, TypeError) as e:
        for s in ("financials", "earnings", "analysts"):
            store(s, [], "skipped_etf" if etf and s == "earnings" else "error", type(e).__name__)
    news, attempts = fetch_news(ticker, cutoff)
    store("news", news, "error" if "ok" not in attempts.values() else None)
    sec_sources = ("filings", "facts", "insiders")
    if etf:
        for s in sec_sources:
            store(s, [], "skipped_etf")
    else:
        try:
            cik = cik_lookup(ticker)
        except (requests.RequestException, OSError, ValueError, LookupError) as e:
            for s in sec_sources:
                store(s, [], "error", type(e).__name__)
        else:
            failed_filings = []
            for s in sec_sources:
                try:
                    if s == "filings":
                        submissions = sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
                        rows = filing_rows(submissions, cutoff)
                        if young and hist is not None and not hist.empty:
                            recent = submissions["filings"]["recent"]
                            ipo_start = str(hist.index[0].date())
                            chunks = [recent]
                            for archive in submissions["filings"].get("files", []):
                                if archive["filingTo"] >= ipo_start and archive["filingFrom"] <= str(cutoff):
                                    chunks.append(
                                        sec_get("https://data.sec.gov/submissions/" + archive["name"]).json()
                                    )
                            ipo_filings = [
                                dict(form=form, date=day)
                                for chunk in chunks
                                for form, day in zip(chunk["form"], chunk["filingDate"])
                                if form in ("424B4", "S-1", "S-1/A", "10-Q", "10-K") and day <= str(cutoff)
                            ]
                    elif s == "facts":
                        rows = fact_rows(
                            sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").json(),
                            cutoff,
                        )
                    else:
                        if status["filings"]["status"] == "error":
                            raise ValueError("缺少 SEC 申报清单")
                        rows = insider_sales(evidence["filings"], cik, cutoff, failed_filings=failed_filings)
                    store(s, rows)
                except (requests.RequestException, LookupError, ValueError, TypeError, ET.ParseError) as e:
                    store(s, [], "error", type(e).__name__)
            if failed_filings:
                status["insiders"]["failed_filings"] = failed_filings
    analysis = None
    if young:
        from .ipo_eval import evaluate_ipo, evidence_rows

        try:
            if hist is None or hist.empty:
                raise ValueError("缺少次新股票日线")
            fin = next(iter(evidence["financials"]), {})
            analysis = evaluate_ipo(
                symbol, hist, asof, fin, ipo_filings, evidence["earnings"], live=live, directory=bars_dir
            )
            store("ipo", evidence_rows(analysis, str(cutoff)))
        except (OSError, ValueError, LookupError, TypeError, requests.RequestException) as exc:
            store("ipo", [], "error", type(exc).__name__)
    return dict(
        symbol=symbol,
        asof=asof,
        **(dict(ipo_analysis=analysis) if young else {}),
        evidence_asof=str(cutoff),
        instrument_type=kind,
        fetched_at=now.isoformat(),
        source_status=status,
        news_attempts=attempts,
        evidence=evidence,
    )


def digest(packet):
    """哈希覆盖除校验值自身外的全部内容，采用 UTF-8、排序键和紧凑 JSON。"""
    blob = json.dumps(
        {k: v for k, v in packet.items() if k != "snapshot_sha256"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def save_snapshot(path, packet):
    packet = dict(packet, snapshot_sha256=digest(packet))
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(packet, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return packet


def load_snapshot(path, symbol, asof):
    packet = json.loads(Path(path).read_text(encoding="utf-8"))
    if (packet["symbol"], packet["asof"], packet["snapshot_sha256"]) != (symbol, asof, digest(packet)):
        raise ValueError(f"快照代码、日期或 SHA-256 不匹配 {path}")
    return packet
