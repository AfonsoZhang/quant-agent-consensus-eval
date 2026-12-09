import json
import math
from decimal import Decimal

import numpy as np

from . import config
from .config import GATE_A_MIN_CONFIDENCE, MAX_ROUND_TRIP_FEE_PCT

GATE_KEYS = ("gate_a_strict_and", "gate_b_veto_only", "gate_c_sizing")


def us_order_fees(delta, shares, items):
    """同一套费表计算单笔或多组合成交规费。delta 为有符号成交额，shares 为绝对股数。"""
    notional = np.abs(delta)
    total = 0.0
    for item in items:
        fee = item.get("flat", 0.0) + item.get("per_share", 0.0) * shares + item.get("rate", 0.0) * notional
        fee = np.clip(fee, item.get("min", 0.0), item.get("max", np.inf))
        if "max_rate" in item:
            fee = np.minimum(fee, item["max_rate"] * notional)
        applicable = delta < 0 if item.get("sell_only") else notional > 0
        total = total + np.where(applicable, fee, 0.0)
    return total


def evaluate_costwall(price_usd, budget_usd, max_rt_fee_pct=MAX_ROUND_TRIP_FEE_PCT, *, items=None):
    if not math.isfinite(max_rt_fee_pct) or max_rt_fee_pct < 0:
        raise ValueError("往返费率红线必须为非负有限数值")
    result = dict(
        price_usd=price_usd,
        budget_usd=budget_usd,
        shares=0,
        notional_usd=0.0,
        rt_fee_usd=0.0,
        rt_fee_pct=None,
        max_rt_fee_pct=max_rt_fee_pct,
        status="FAIL_NO_CASH",
        reason="",
        **{"pass": False},
    )
    if budget_usd is None:
        result["reason"] = "COSTWALL_FAIL: 可用美金缺失"
        return result
    if not math.isfinite(budget_usd):
        raise ValueError("预算必须为有限数值")
    if price_usd is None or not math.isfinite(price_usd) or price_usd <= 0:
        result.update(price_usd=None, reason="COSTWALL_FAIL: 缺少信号日有效原始收盘价")
        return result
    # 用十进制向下取整，避免 1.00 // 0.10 在浮点数下少算一股。
    price = Decimal(str(price_usd))
    shares = int(Decimal(str(max(0.0, budget_usd))) // price)
    if shares == 0:
        result["reason"] = "COSTWALL_FAIL: 预算不足 1 股"
        return result
    notional = float(shares * price)
    if items is None:
        items = json.loads(config.FEES.read_text())["US"]["items"]
    fee = float(us_order_fees(notional, shares, items) + us_order_fees(-notional, shares, items))
    pct = fee / notional
    passed = pct <= max_rt_fee_pct
    result.update(
        shares=shares,
        notional_usd=notional,
        rt_fee_usd=fee,
        rt_fee_pct=pct,
        status="PASS" if passed else "FAIL_TOO_SMALL",
        reason="往返费率通过" if passed else f"费率超红线（往返 {pct:.2%} > {max_rt_fee_pct:.2%}）",
    )
    result["pass"] = passed
    return result


def evaluate_gates(quant_direction, layer1, agent_direction, confidence):
    if agent_direction not in ("BUY", "NEUTRAL", "SELL") or not 0 <= confidence <= 1:
        raise ValueError("评审方向或置信度无效")
    if layer1 not in ("PASS", "WARN", "VETO"):
        raise ValueError("第一层状态无效")
    if layer1 == "VETO":
        status, reason = "BLOCKED_BY_LAYER1_VETO", "第一层触发否决"
    elif quant_direction != "BUY":
        status, reason = "NO_QUANT_BUY", "无量化买入信号"
    elif agent_direction == "SELL":
        status, reason = "CONFLICT_AGENT_SELL", "评审与量化买入信号冲突"
    elif agent_direction == "NEUTRAL":
        status, reason = "QUANT_BUY_AGENT_NEUTRAL", "量化看多，评审中性"
    else:
        status, reason = "ALIGNED_BUY", "量化与评审均看多"
        if confidence < GATE_A_MIN_CONFIDENCE:
            reason += "，置信度未达到严格门槛"
    allowed = status in ("ALIGNED_BUY", "QUANT_BUY_AGENT_NEUTRAL")
    strict = status == "ALIGNED_BUY" and confidence >= GATE_A_MIN_CONFIDENCE
    size = (1.0 if agent_direction == "BUY" else 0.5) if allowed else 0.0
    return dict(
        agreement_status=status,
        reason=reason,
        gate_a_strict_and=dict(decision="INVEST" if strict else "SKIP", size=float(strict)),
        gate_b_veto_only=dict(decision="INVEST" if allowed else "SKIP", size=float(allowed)),
        gate_c_sizing=dict(decision={0: "SKIP", 0.5: "INVEST_HALF", 1: "INVEST_FULL"}[size], size=size),
    )


def portfolio_action(candidate, gates, layer1, agent_direction):
    if candidate["is_held"]:
        if layer1 == "VETO" or agent_direction == "SELL":
            return "持仓预警（评审看空/触发红牌，考虑减仓或设止损）"
        if candidate.get("quant_direction") == "IPO_TRACK":
            return "次新持仓专项跟踪（见估值对标与 IPO 窗口）"
        if agent_direction is None:
            return "持仓跟踪（评审未完成）"
        if candidate["quant_status"] != "SCORED":
            return "持仓跟踪（量化样本不足/ETF，按基本面评审监控）"
        if candidate["quant_direction"] == "BUY" and agent_direction == "BUY":
            return "双确认持仓（可持有/逢低加仓）"
        if candidate["quant_direction"] == "SELL":
            return "量化转弱（评审未看空，保持警惕）"
        return "继续持有观察"
    if candidate.get("quant_direction") == "IPO_TRACK":
        return (
            "次新观察预警"
            if layer1 == "VETO" or agent_direction == "SELL"
            else "次新专项跟踪（见估值对标与 IPO 窗口）"
        )
    if gates[GATE_KEYS[0]]["decision"] == "INVEST":
        return "双确认可投入（满足同向策略）"
    if gates[GATE_KEYS[1]]["decision"] == "INVEST":
        return "暂不投入（量化看多但评审中性/未强确认）"
    return "不投入（方向分歧或触发风控）"
