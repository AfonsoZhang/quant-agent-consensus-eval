"""读取美股量化候选和持仓，保留原始排名与评审身份。"""

import argparse
import json
from datetime import date
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "trading_eval"

from . import config as c
from .us_bars import cached_bars, get_bars, symbol_code, symbols_arg


def load_signal(signal=None, symbols=None, top_n=c.TOP_K, include_held=True):
    if top_n < 1:
        raise ValueError("top_n 须为正整数")
    if signal is None:
        signal = max(c.SIGNALS_DIR.glob("us_signal_????-??-??.json"), default=None)
    if not signal and not symbols:
        raise ValueError("未找到美股信号，请先运行 us_quant.py")
    data = json.loads(Path(signal).read_text()) if signal else {}
    top = sorted(data.get("candidates", []), key=lambda r: r["rank"])[:top_n]
    tracked = data.get("holdings_summary", [])
    by_symbol = {r["symbol"]: r for r in [*data.get("eligible_scores", []), *top, *tracked]}
    selected = (
        symbols_arg(symbols) if symbols else [r["symbol"] for r in top + (tracked if include_held else [])]
    )
    candidates = []
    for s in dict.fromkeys(selected):
        row = dict(
            symbol=symbol_code(s),
            name=None,
            rank=None,
            pred_score=None,
            vol_20d=None,
            dd_60d=None,
            quant_status="UNSCORED",
            quant_direction="HOLD_REVIEW",
            is_held=False,
            is_watched=False,
            held_qty=None,
            cost_price=None,
            pl_ratio=None,
        )
        row.update(by_symbol.get(s, {}))
        row["is_top_candidate"] = s in {r["symbol"] for r in top}
        candidates.append(row)
    if data:
        asof = date.fromisoformat(data["asof"]).isoformat()
    else:
        try:
            benchmark, _ = get_bars("US.SPY")
        except RuntimeError:
            benchmark, _ = cached_bars("US.SPY")
        asof = str(benchmark.index[-1].date())
    return dict(
        asof=asof,
        mode="manual" if symbols else "us_lightgbm",
        regime=data.get("regime", {}),
        account=c.account_summary(data.get("account")),
        candidates=candidates,
    )


def add_selection_args(parser):
    parser.add_argument("--signal", type=Path)
    parser.add_argument("--symbols", help="逗号分隔的美股代码（覆盖选择范围）")
    parser.add_argument("--top-n", type=int, default=c.TOP_K)
    parser.add_argument("--include-held", action=argparse.BooleanOptionalAction, default=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_args(parser)
    args = parser.parse_args()
    print(json.dumps(load_signal(**vars(args)), ensure_ascii=False, indent=2))
