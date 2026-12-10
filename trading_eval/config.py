import math
from pathlib import Path
from zoneinfo import ZoneInfo

PACKAGE_DIR = Path(__file__).resolve().parent
CACHE_DIR = PACKAGE_DIR / "cache"
BARS_DIR = CACHE_DIR / "bars"
SIGNALS_DIR = PACKAGE_DIR / "signals"
RUNS_DIR = PACKAGE_DIR / "runs"
SHADOW_LOG_PATH = PACKAGE_DIR / "shadow_log.jsonl"
WATCHLIST = None
FEES = PACKAGE_DIR / "fees_us.json"
US_TZ = ZoneInfo("America/New_York")
_SECTOR_GROUPS = {
    "SMH": "NVDA AVGO AMD TXN QCOM AMAT LRCX KLAC MU ARM TSM ASML MRVL ON MCHP ADI NXPI",
    "IGV": "MSFT ORCL CRM NOW ADBE INTU PANW CRWD FTNT SNPS CDNS PLTR DDOG NET SNOW ZS MDB APP OKTA TEAM WDAY ANT",
    "XLK": "AAPL CSCO ACN IBM ANET SMCI DELL HPE SHOP MSTR",
    "XLY": "UBER ABNB DASH RDDT GOOGL META AMZN TSLA NFLX DIS TMUS VZ T CMCSA HD LOW TGT NKE SBUX MCD CMG BKNG MAR",
    "XLP": "WMT COST PG KO PEP PM MO CL MDLZ",
    "XLF": "JPM BAC WFC GS MS C BLK SCHW V MA AXP PYPL SPGI MCO CB PGR MMC ICE COIN",
    "XLV": "UNH LLY JNJ ABBV MRK PFE TMO ABT DHR ISRG AMGN GILD VRTX REGN SYK BMY",
    "XLE": "XOM CVX COP SLB",
    "XLI": "VRT MOD CAT DE GE GEV HON UNP UPS RTX LMT NOC BA ETN PH LIN CEG VST NEE FCX SPCX",
}
SECTOR_ETFS = tuple("US." + s for s in "SMH IGV XLK XLF XLV XLE XLI XLP XLY".split())
SECTOR_ETF_MAP = {
    "US." + ticker: "US." + sector
    for sector, tickers in _SECTOR_GROUPS.items() for ticker in tickers.split()
}
US_UNIVERSE = tuple(SECTOR_ETF_MAP)
BENCHMARKS = ("US.SPY", "US.QQQ")
MACRO_TICKERS = {"MACRO.VIX": "^VIX", "MACRO.TNX": "^TNX", "MACRO.DXY": "DX-Y.NYB"}
MARKET_FACTORS = (*BENCHMARKS, *SECTOR_ETFS, *MACRO_TICKERS)
MIN_MATURE_BARS = 252
V1_UNIQUE_SCORE_RATIO = 22 / 31  # 2026-12-08 升级前冻结信号的不同预测分占比。
HORIZON_DAYS = 20
PURGE_GAP_DAYS = 21
STEP_DAYS = 63
MIN_TRAIN_DAYS = 504
INNER_VAL_RATIO = 0.15
TOP_K = 6
TARGET_VOL = 0.20
MAX_ROUND_TRIP_FEE_PCT = 0.006
SLIPPAGE = 0.0005
RESEARCH_CAPITAL = 100_000
LGBM_PARAMS = dict(
    max_depth=4,
    num_leaves=15,
    min_child_samples=80,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=8.0,
    reg_alpha=1.0,
    learning_rate=0.03,
    n_estimators=500,
    random_state=42,
    verbosity=-1,
    n_jobs=4,
)
EARNINGS_BLACKOUT_DAYS = 3
SHORT_WARN, SHORT_VETO = 0.15, 0.30
MARGIN_DISTRESS = -0.20
EPS_MISS_WARN, EPS_MISS_VETO = -0.10, -0.25
INSIDER_CLUSTER = 3
RISK_LOOKBACK_DAYS = 90
OFFERING_WINDOW_DAYS = 30
GATE_A_MIN_CONFIDENCE = 0.55
BACKENDS = ("codex", "claude", "gemini", "openai", "deepseek", "mock")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_BACKEND = "codex"
DEFAULT_EFFORT = "low"
CLI_TIMEOUT = 180
INDICATORS = dict(
    fundamental_quality="基本面质量",
    growth_and_earnings="增长与盈利",
    catalyst_and_moat="催化与护城河",
    valuation_odds="估值胜算",
    sentiment_and_positioning="情绪与持仓拥挤度",
    governance_and_filing_risk="治理与披露安全度",
)


def account_summary(account=None, cash_usd=None):
    """source 标识美元现金的来源。现金覆盖仍保留 OpenD 的持仓市值。"""
    account = account or {}
    cash = account.get("cash_usd") if cash_usd is None else cash_usd
    if cash is not None and not math.isfinite(cash):
        raise ValueError("美元现金必须为有限数值")
    source = "cli" if cash_usd is not None else account.get("source", "unavailable")
    return dict(
        cash_usd=cash,
        position_value_usd=account.get("position_value_usd"),
        source=source if cash is not None else "unavailable",
    )
