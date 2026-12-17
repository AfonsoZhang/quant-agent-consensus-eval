"""Freeze a public signal, evaluate every selected candidate, and update the forward scoreboard."""

import argparse
import fcntl
import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import timestamp_proof
from scripts.freeze_manifest import sha256, verify
from trading_eval import config
from trading_eval.gates import GATE_KEYS
from trading_eval.review_shadow import next_open


class LateWindowError(Exception):
    """A fresh cohort evaluation would start at or after its cutoff."""


def check_pre_open_window(asof, now=None, min_lead_minutes=15):
    opening = next_open(asof)
    current = (now or datetime.now(config.US_TZ)).astimezone(config.US_TZ)
    cutoff = opening - timedelta(minutes=min_lead_minutes)
    return current < cutoff, opening, cutoff, current


def command(script, *args, check=True):
    return subprocess.run([sys.executable, str(ROOT / "trading_eval" / script), *map(str, args)],
                          cwd=ROOT, check=check)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def log_bytes(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    for row in rows)


def finish_log(cohort, log):
    """Recover a stopped publication from its immutable trace without evaluating again."""
    manifest = read_json(cohort / "cohort_manifest.json")
    for name, expected in manifest["files"].items():
        if sha256(cohort / name) != expected:
            raise ValueError(f"Changed published artifact: {cohort.name}/{name}")
    rows = [r["shadow_record"] for r in records(cohort / "eval_trace.jsonl")]
    suffix = log_bytes(rows)
    end = manifest["shadow_log_bytes"]
    start = end - len(suffix)
    with log.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        prefix = out.read(end)
        if (start < 0 or len(prefix) < start or not suffix.startswith(prefix[start:])
                or hashlib.sha256(prefix[:start] + suffix).hexdigest() != manifest["shadow_log_sha256"]):
            raise ValueError(f"Conflicting sealed shadow log prefix for {cohort.name}")
        if len(prefix) < end:
            out.write(suffix[len(prefix) - start:])
            out.flush()
            os.fsync(out.fileno())


def timestamp_cohort(manifest_path):
    receipt = timestamp_proof.stamp_file(manifest_path)
    signed = datetime.fromisoformat(receipt["digicert_utc"][:19]).replace(tzinfo=timezone.utc)
    opening = next_open(read_json(manifest_path)["asof"])
    status = "PRE-OPEN TSA" if signed < opening else "WARNING: LATE TSA; ineligible for public results"
    print(f"{status} | DigiCert {receipt['digicert_utc']} | open {opening.isoformat()}")
    return signed


def publish(args, work, runs, cohorts, protocol_hash):
    command("us_quant.py", "--top-k", args.top_k, "--holdings-source", "none",
            "--cached-bars-only", "--output-dir", work)
    signal_path, = work.glob("us_signal_*.json")
    signal = read_json(signal_path)
    asof = date.fromisoformat(signal["asof"]).isoformat()
    dest = cohorts / asof
    if dest.exists():
        print(f"{asof} already frozen; retaining original decisions.")
        return dest
    ok, opening, cutoff, current = check_pre_open_window(asof, min_lead_minutes=args.min_lead_minutes)
    if not ok and not args.allow_late and not args.no_timestamp:
        raise LateWindowError(f"asof={asof} current={current.isoformat()} "
                              f"cutoff={cutoff.isoformat()} opening={opening.isoformat()}")
    candidates = [q["symbol"] for q in signal["candidates"]]
    if not candidates or signal["holdings_sources"] or signal["holdings_summary"]:
        raise ValueError("Expected a nonempty public-only signal")
    if not signal["model_diagnostics"]["pit_coverage_pct"]:
        raise ValueError("Signal has no usable PIT coverage. Populate the SEC cache first.")
    # Isolate concurrent/manual evaluations. A failed role still produces a report and SKIP.
    ledger = work / "shadow.jsonl"
    model_args = ["--model", args.model] if args.model else []
    result = command("run_eval.py", "--signal", signal_path, "--top-n", args.top_k, "--no-include-held",
                     "--backend", args.backend, *model_args, "--effort", args.effort, "--depth", args.depth,
                     "--workers", args.workers, "--output-dir", runs,
                     "--shadow-log", ledger, check=False)
    if not ledger.is_file():
        raise RuntimeError(f"Evaluation produced no complete shadow records (exit {result.returncode})")
    rows = records(ledger)
    if [r["symbol"] for r in rows] != candidates or len({r["run_id"] for r in rows}) != 1:
        raise ValueError("Shadow records do not match the selected cohort")
    if result.returncode and not (result.returncode == 1 and any(r["evaluation_status"] == "error" for r in rows)):
        result.check_returncode()
    run = runs / rows[0]["run_id"]
    stage = work / "publish"
    stage.mkdir()
    shutil.copyfile(signal_path, stage / "signal.json")
    shutil.copyfile(signal_path.with_suffix(".md"), stage / "signal.md")
    shutil.copyfile(run / "eval_report.md", stage / "eval_report.md")
    trace_path = (dest / "eval_trace.jsonl").relative_to(ROOT).as_posix()
    report = read_json(run / "eval_report.json")
    for stock in report["stocks"]:
        stock["snapshot"] = trace_path
    (stage / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Embed the exact inputs in the public trace. The raw run directory can then stay ignored.
    with (stage / "eval_trace.jsonl").open("x", encoding="utf-8") as out:
        for item, row in zip(records(run / "eval_trace.jsonl"), rows, strict=True):
            row["protocol_manifest_sha256"] = protocol_hash
            if item["quant"]["symbol"] != row["symbol"]:
                raise ValueError("Trace and log order differ")
            item["evidence_packet"] = read_json(ROOT / item["snapshot"])
            item["snapshot"] = trace_path
            item["shadow_record"] = row
            out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    decided = max(datetime.fromisoformat(r["decided_at"]) for r in rows)
    with (ROOT / "shadow_log.jsonl").open("rb") as log:
        fcntl.flock(log, fcntl.LOCK_SH)
        prior = log.read()
    if prior and (not prior.endswith(b"\n") or any(json.loads(line)["asof"] == asof for line in prior.splitlines())):
        raise ValueError("Cannot append cohort to the existing shadow log")
    sealed_log = prior + log_bytes(rows)
    manifest = dict(asof=asof, decided_at_utc=decided.astimezone(timezone.utc).isoformat(),
                    decided_at_et=decided.astimezone(config.US_TZ).isoformat(),
                    protocol_manifest_sha256=protocol_hash,
                    shadow_log_sha256=hashlib.sha256(sealed_log).hexdigest(),
                    shadow_log_bytes=len(sealed_log), timestamp_required=not args.no_timestamp,
                    n_candidates=len(rows), files={p.name: sha256(p) for p in sorted(stage.iterdir())})
    for label, key in zip(("a", "b"), GATE_KEYS[:2]):
        manifest[f"gate_{label}_invest_symbols"] = [r["symbol"] for r in rows if r["gates"][key]["decision"] == "INVEST"]
    (stage / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    verify()
    if sha256(ROOT / "protocol_manifest.json") != protocol_hash:
        raise ValueError("Protocol changed during evaluation")
    stage.rename(dest)
    return dest


def review_scoreboard(log, *, check=True):
    return command("review_shadow.py", "--shadow-log", log, "--bars-dir", config.BARS_DIR,
                   "--out", ROOT / "SHADOW_SCOREBOARD.md", check=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--backend", choices=config.BACKENDS, default=config.DEFAULT_BACKEND)
    parser.add_argument("--model")
    parser.add_argument("--effort", default=config.DEFAULT_EFFORT)
    parser.add_argument("--depth", choices=("standard", "fast"), default="standard")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-lead-minutes", type=int, default=15,
                        help="Start fresh timestamped evaluations strictly before the next open minus this many minutes")
    parser.add_argument("--allow-late", action="store_true",
                        help="Allow a timestamped evaluation at or after the cutoff. "
                             "Rehearsals with --no-timestamp already bypass it.")
    parser.add_argument("--skip-bars-refresh", action="store_true")
    parser.add_argument("--skip-pit-refresh", action="store_true")
    parser.add_argument("--no-timestamp", action="store_true", help="Skip external timestamp services for a rehearsal")
    args = parser.parse_args()
    if min(args.top_k, args.workers) < 1:
        parser.error("--top-k and --workers must be positive")
    if args.min_lead_minutes < 0:
        parser.error("--min-lead-minutes must be >= 0")
    verify()
    protocol_hash = sha256(ROOT / "protocol_manifest.json")
    cohorts = ROOT / "cohorts"
    runs = cohorts / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    log = ROOT / "shadow_log.jsonl"
    with (runs / ".publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for manifest in sorted(cohorts.glob("????-??-??/cohort_manifest.json")):
            finish_log(manifest.parent, log)
            if not args.no_timestamp and read_json(manifest)["timestamp_required"] and not (manifest.parent / "timestamp_receipt.json").exists():
                timestamp_cohort(manifest)
        if not args.skip_bars_refresh:
            command("us_bars.py", "--refresh")
        if not args.skip_pit_refresh:
            command("pit_fundamentals.py")
        with tempfile.TemporaryDirectory(dir=runs) as directory:
            try:
                dest = publish(args, Path(directory), runs, cohorts, protocol_hash)
            except LateWindowError as exc:
                print(f"ABORTED: LATE / PRE-OPEN WINDOW MISSED | {exc}", file=sys.stderr)
                if log.exists():
                    review_scoreboard(log, check=False)
                return 2
        finish_log(dest, log)
        manifest_path = dest / "cohort_manifest.json"
        signed = None
        if not args.no_timestamp and read_json(manifest_path)["timestamp_required"]:
            signed = timestamp_cohort(manifest_path)
        review_scoreboard(log)
        manifest = read_json(dest / "cohort_manifest.json")
        stamp = datetime.fromisoformat(manifest["decided_at_et"])
        opening = next_open(manifest["asof"])
        status = "PRE-OPEN" if stamp < opening and (signed is None or signed < opening) else "WARNING: LATE / INTRADAY OR LATER; ineligible for public results"
        print(f"{status} | decided {stamp.isoformat()} | next scheduled open {opening.isoformat()}")


if __name__ == "__main__":
    sys.exit(main())
