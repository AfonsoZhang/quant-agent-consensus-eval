"""结构化调用及审计。每只股票使用独立客户端，同轮角色可以并发。"""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from . import config

REF = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*-[^\[\]\s]+)\]")


class RoleError(RuntimeError):
    pass


def parse_object(value):
    if isinstance(value, str):
        raw = value.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S | re.I)
        value = json.loads(fenced[1] if fenced else raw)
    if not isinstance(value, dict):
        raise ValueError("模型输出须为 JSON 对象")
    return value


def claim_references(output):
    cited = set()
    for key, value in output.items():
        if key in ("cited_evidence_ids", "direction"):
            continue
        for claim in value if isinstance(value, list) else [value]:
            if isinstance(claim, str):
                refs = set(REF.findall(claim))
                if not refs and "信息缺失" not in claim:
                    raise ValueError(f"{key} 缺少证据引用")
                cited.update(refs)
    return cited


def check_grounding(output, packet):
    valid = {r["id"] for rows in packet["evidence"].values() for r in rows}
    listed = set(output["cited_evidence_ids"])
    cited = claim_references(output)
    if cited != listed or not listed <= valid:
        raise ValueError(f"引用未列出或不存在 {sorted((cited ^ listed) | (listed - valid))}")


def mock_output(role, payload):
    rows = payload["packet"]["evidence"]
    fin = next(iter(rows.get("financials", []) or rows.get("facts", [])), {})
    forecast = next(iter(rows.get("earnings", [])), {})
    event = next(iter(rows.get("filings", []) or rows.get("news", [])), {})
    alerts = [r for r in payload["layer1"]["rules"] if r["severity"] != "PASS"]

    def describe(row, label):
        if not row:
            return f"{label}信息缺失"
        return f"{label}：{row.get('title', '')} [{row['id']}]"

    quality = describe(fin, "最近财报")
    catalyst = describe(event, "已披露事件")
    bear = f"需核对财报事项：{forecast['title']} [{forecast['id']}]" if forecast else "公司财报信息缺失"
    if alerts:
        a = alerts[0]
        bear = a["summary"] + " " + (" ".join(f"[{i}]" for i in a["evidence_ids"]) or "信息缺失")
    views = dict(fundamental_view=quality, sentiment_view=catalyst, bull_thesis=catalyst, bear_thesis=bear)
    if role == "risk_judge":
        verdict = payload["layer1"]["verdict"]
        missing = sum(
            s["status"] not in ("ok", "skipped_etf") for s in payload["packet"]["source_status"].values()
        )
        direction = "SELL" if verdict == "VETO" else "NEUTRAL"
        scores = dict.fromkeys(config.INDICATORS, 3)
        if alerts:
            scores["governance_and_filing_risk"] = 1 if verdict == "VETO" else 2
        output = dict(
            scorecard=scores,
            direction=direction,
            confidence=max(0.10, 0.60 - 0.05 * missing),
            bull_bear_divergence=0.5,
            key_risks=[bear],
            key_catalysts=[catalyst],
            judge_summary=f"模拟裁决。{quality}。{bear}",
        )
    elif role == "dual_analyst_debate":
        output = views
    else:
        key = {
            "fundamental_analyst": "fundamental_view",
            "news_sentiment_analyst": "sentiment_view",
            "bull_researcher": "bull_thesis",
            "bear_researcher": "bear_thesis",
        }[role]
        output = {key: views[key]}
    output["cited_evidence_ids"] = sorted(claim_references(output))
    return output


class LLMClient:
    def __init__(self, backend=config.DEFAULT_BACKEND, model=None, effort=config.DEFAULT_EFFORT):
        if backend not in config.BACKENDS:
            raise ValueError(f"未知后端 {backend}")
        self.backend = backend
        self.model = model
        if backend == "deepseek":
            self.model = model or os.getenv("DEEPSEEK_MODEL") or config.DEFAULT_DEEPSEEK_MODEL
        elif backend == "openai":
            self.model = model or os.getenv("OPENAI_MODEL")
        self.effort = effort
        self.calls = {}

    def call_structured(self, system_prompt: str, user_prompt: str, schema: dict, role: str) -> dict:
        started = time.monotonic()
        errors = []
        try:
            payload = parse_object(user_prompt)
        except ValueError:
            payload = {}
        for attempt in range(1, 3):
            try:
                system = system_prompt
                if errors:
                    system += "\n上次输出失败，请修正以下具体错误。\n" + errors[-1]
                value = (
                    mock_output(role, payload)
                    if self.backend == "mock"
                    else self._invoke(system, user_prompt, schema)
                )
                output = parse_object(value)
                json.dumps(output, allow_nan=False)
                Draft202012Validator(schema).validate(output)
                if "packet" in payload and "cited_evidence_ids" in schema.get("properties", {}):
                    check_grounding(output, payload["packet"])
                return output
            except Exception as exc:
                if isinstance(exc, (OSError, subprocess.SubprocessError)) or (
                    self.backend in ("openai", "deepseek") and not isinstance(exc, ValueError)
                ):
                    detail = "backend request failed"
                else:
                    detail = exc.message if isinstance(exc, ValidationError) else str(exc)
                errors.append(f"{type(exc).__name__}: {detail}"[:2500])
            finally:
                self.calls[role] = dict(
                    backend=self.backend,
                    model=self.model or ("mock" if self.backend == "mock" else "cli-default"),
                    effort=self.effort if self.backend == "codex" else None,
                    elapsed_seconds=round(time.monotonic() - started, 4),
                    attempts=attempt,
                    errors=list(errors),
                )
        raise RoleError(f"{role} 两次调用均失败：{errors[-1]}")

    def _invoke(self, system, user, schema):
        fmt = json.dumps(schema, ensure_ascii=False)
        instruction = system + "\n严格按照下列 JSON Schema 返回单个 JSON 对象。\n" + fmt
        if self.backend in ("openai", "deepseek"):
            options = dict(timeout=config.CLI_TIMEOUT, max_retries=0)
            response_format = {"type": "json_object"}
            if self.backend == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("请设置 DEEPSEEK_API_KEY")
                options.update(api_key=api_key, base_url=os.getenv("DEEPSEEK_BASE_URL") or config.DEEPSEEK_BASE_URL)
            elif not self.model:
                raise ValueError("请设置 OPENAI_MODEL 或 --model")
            elif "deepseek" not in os.getenv("OPENAI_BASE_URL", "").lower() and not self.model.lower().startswith("deepseek"):
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "us_equity_review", "strict": True, "schema": schema},
                }

            from openai import OpenAI

            with OpenAI(**options) as client:
                reply = client.chat.completions.create(
                    model=self.model,
                    response_format=response_format,
                    messages=[dict(role="system", content=instruction), dict(role="user", content=user)],
                )
            return reply.choices[0].message.content
        prompt = instruction + "\n\n以下是待评审的 JSON 数据。\n" + user
        with tempfile.TemporaryDirectory(prefix="trading-eval-") as tmp:
            directory = Path(tmp)
            if self.backend == "codex":
                spec, out = directory / "schema.json", directory / "answer.json"
                spec.write_text(fmt, encoding="utf-8")
                cmd = [
                    "codex",
                    "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "-s",
                    "read-only",
                    "-C",
                    tmp,
                    "--output-schema",
                    str(spec),
                    "-o",
                    str(out),
                    "-c",
                    "model_reasoning_effort=" + json.dumps(self.effort),
                ]
            elif self.backend == "claude":
                cmd = [
                    "claude",
                    "-p",
                    "--output-format",
                    "json",
                    "--json-schema",
                    fmt,
                    "--no-session-persistence",
                    "--tools",
                    "",
                ]
            else:
                cmd = ["gemini", "-p", "请处理标准输入中的 JSON 评审任务。", "--output-format", "json"]
            if self.model:
                cmd.extend(["--model" if self.backend == "claude" else "-m", self.model])
            if self.backend == "codex":
                cmd.append("-")
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=config.CLI_TIMEOUT,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(
                    f"{self.backend} exited with status {proc.returncode}"
                )
            if self.backend == "codex":
                return out.read_text(encoding="utf-8")
            envelope = parse_object(proc.stdout)
            if envelope.get("is_error") or envelope.get("error"):
                raise ValueError(f"{self.backend} returned an error response")
            if self.backend == "claude":
                return envelope.get("structured_output") or envelope["result"]
            return envelope.get("response", envelope)
