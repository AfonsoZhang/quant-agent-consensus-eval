"""Offline citation diagnostics on the first ten DeepSeek cohorts.

Read-only. This candidate check is deliberately outside the registered scorer.
No call, retry, regenerated judgement, portfolio decision or manifest write.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trading_eval.agents import SCHEMAS
from trading_eval.llm_client import REF, check_grounding
from trading_eval.review_shadow import next_open

MANIFEST = "b3b761d0ee3c7478fd35aab17d6cc94a1f7f9c561c3070bdce1d7c02ee715408"
START, END = "2026-12-10", "2026-12-24"


def available_ids(packet):
    return {item["id"] for group in packet["evidence"].values() for item in group}


def candidate_schema(role, packet):
    """Build a per-packet candidate contract without mutating the frozen shared schema."""
    schema = SCHEMAS[role]
    props = dict(schema["properties"])
    allowed = sorted(available_ids(packet))
    # An empty packet permits an empty list only. Empty enums are invalid JSON Schema.
    props["cited_evidence_ids"] = (
        {"type": "array", "items": {"type": "string", "enum": allowed}}
        if allowed else {"type": "array", "maxItems": 0}
    )
    if role == "risk_judge":
        for field in ("key_risks", "key_catalysts"):
            props[field] = {"type": "array", "items": {
                "type": "string", "pattern": r"信息缺失|" + REF.pattern,
            }}
    return {**schema, "properties": props}


def validate_candidate(role, output, packet):
    """Constrain ID membership first, then require identical inline and listed sets."""
    Draft202012Validator(candidate_schema(role, packet)).validate(output)
    check_grounding(output, packet)


def classify(error, valid):
    """Use only the saved diagnostic. Set differences do not identify their direction."""
    if "key_risks 缺少证据引用" in error:
        return "risk_without_reference"
    if "引用未列出或不存在" not in error:
        raise ValueError("Unexpected error category in the fixed sample")
    ids = set(re.findall(r"'([^']+)'", error.split("引用未列出或不存在", 1)[1]))
    if not ids:
        raise ValueError("No identifiers in the saved mismatch")
    return "unknown_id" if ids - valid else "known_id_mismatch"


def selected(record):
    return (START <= record["asof"] <= END
            and record["backend"] == "deepseek"
            and record["model"] == "deepseek-flash"
            and record["depth"] == "standard"
            and record.get("protocol_manifest_sha256") == MANIFEST)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def key(record):
    return record["run_id"], record["symbol"]


def frozen_rows():
    # The growing log is filtered by protocol and dates to keep future cohorts separate.
    pending = {}
    for record in records(ROOT / "shadow_log.jsonl"):
        if selected(record):
            if key(record) in pending:
                raise ValueError("Duplicate shadow record")
            pending[key(record)] = record
    for path in sorted((ROOT / "cohorts").glob("*/eval_trace.jsonl")):
        if not START <= path.parent.name <= END:
            continue
        for row in records(path):
            record = row["shadow_record"]
            if not selected(record):
                continue
            if (pending.pop(key(record), None) != record or path.parent.name != record["asof"]
                    or record["evaluation_status"] != row["agents"]["status"]
                    or record["snapshot_sha256"] != row["evidence_packet"]["snapshot_sha256"]):
                raise ValueError("Shadow log and trace disagree")
            yield row
    if pending:
        raise ValueError("Missing traces for selected shadow records")


def audit():
    counts = Counter()
    failures = []
    seen = set()
    for trace in frozen_rows():
        record = trace["shadow_record"]
        stamp = datetime.fromisoformat(record["decided_at"])
        if stamp.tzinfo is None:
            raise ValueError("Missing timezone")
        if stamp >= next_open(record["asof"]):
            counts["late"] += 1
            continue
        pair = record["asof"], record["symbol"]
        if pair in seen:
            raise ValueError("Duplicate eligible symbol and signal date")
        seen.add(pair)
        packet = trace["evidence_packet"]
        agents = trace["agents"]
        counts["eligible"] += 1
        for role, output in agents["roles"].items():
            validate_candidate(role, output, packet)
            counts["retained_role_outputs"] += 1
        if agents["status"] == "ok":
            counts["ok"] += 1
            continue
        if agents["status"] != "error" or len(agents["errors"]) != 1:
            raise ValueError("Unexpected failure layout in fixed cohort")
        error = agents["errors"][0]
        reason = classify(error, available_ids(packet))
        counts[reason] += 1
        failures.append({"asof": pair[0], "symbol": pair[1], "role": error.split()[0],
                         "reason": reason})
    return {"counts": dict(sorted(counts.items())), "failures": failures}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
