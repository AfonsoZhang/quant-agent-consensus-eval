# Quant Agent Consensus Eval

[Forward scoreboard](SHADOW_SCOREBOARD.md) · [Frozen protocol](PROTOCOL.md) · [Citation diagnostics](docs/citation_audit.json)

Does an evidence-grounded analyst debate improve on a quantitative equity screen? This benchmark freezes the quant picks, agent decisions and entry deadline together, so researchers can compare the same candidates under different decision rules. The historical study evaluates the quant screen. Performance of the agent gates is an open forward question.

```mermaid
flowchart TD
    A[Completed US bars + SEC filings + macro and sector ETFs] --> B[LightGBM mature-equity ranking]
    A --> I[Separate young IPO track]
    B --> C[Top-K quant BUY candidates]
    C --> Q[Quant-Only]
    C --> D[Frozen evidence packet]
    D --> E[Nine risk rules]
    D --> F[Fundamental and sentiment analysts → bull and bear → risk judge]
    E --> G[Gate A strict AND / Gate B veto / Gate C sizing]
    F --> G
    Q --> H[Pre-open decision log → forward returns vs SPY]
    G --> H
```

## Historical v2 walk-forward results

The latest fit used **294,821 training rows** and scored **139 mature equities**, with SEC point-in-time coverage of **99.3%** on that cross-section. LightGBM split gain was 35.7% price/volume, 36.0% PIT fundamentals and 28.3% macro/sector. Across 28 expanding windows, the mean daily out-of-sample Rank-IC was **0.0204**. The overlapping labels limit inference from daily ICs. [Full v2 report](quant_backtest_report.md)

| Historical portfolio | Cumulative net return |
|---|---:|
| Quant Top-6 | +112.9% |
| SPY buy and hold | +147.7% |
| Eligible equities, equal weight | +288.3% |

The quant strategy lagged both benchmarks over 86 complete holding periods from January 2020 to November 2026. It ranked at the 96th percentile against 200 random portfolios matched on dates, position count, volatility screen and exposure (one-sided empirical **p = 0.0448**, plus-one correction). That test measures selection within a fixed current universe. Missing delisted names and historical membership introduce survivorship bias. Simulated net returns include a fixed US fee schedule and 5 bp one-way slippage. [Backtest assumptions and daily results](quant_backtest_report.md)

## Live forward shadow benchmark

**[Forward scoreboard](SHADOW_SCOREBOARD.md)** · The first cohort was recorded on the 2026-12-09 signal date. See the log for actual decision times and eligibility. Forward cohorts use up to 15 candidates and compare Quant-Only, strict dual confirmation, veto-only, confidence-independent tiered sizing and matched SPY. The scoreboard debits skipped opportunities by reserving capital for every candidate. [Protocol](PROTOCOL.md) · [Frozen hashes](protocol_manifest.json) · [Append-only log](shadow_log.jsonl) · [Scoreboard](SHADOW_SCOREBOARD.md)

### Verify when the decisions existed

Git author and committer dates can be set locally. The baseline and each public cohort therefore carry a DigiCert-signed RFC 3161 reply and an OpenTimestamps proof. The cohort manifest also seals the exact prefix of the append-only log. The Python verifier uses system OpenSSL and the Linux CA store to authenticate the UTC time and match the manifest digest. For a cohort, substitute `cohorts/<asof>/cohort_manifest.json` for the baseline filename.

```bash
python3 scripts/timestamp_proof.py verify protocol_manifest.json
openssl ts -verify -data protocol_manifest.json -in protocol_manifest.json.tsr -CApath /etc/ssl/certs
ots upgrade protocol_manifest.json.ots
ots verify protocol_manifest.json.ots
```

The last two commands use the standard OpenTimestamps client. New submissions show a pending calendar commitment. Once a block attestation is available, verify it against Bitcoin Core. The DigiCert time can be checked immediately. Public release before the entry deadline is checked separately. [Protocol](PROTOCOL.md) · [OpenTimestamps client](https://github.com/opentimestamps/opentimestamps-client)

## Quickstart

Use Python 3.10 or 3.12 on Linux. These commands run offline after dependencies are installed.

```bash
python3 -m pip install -r requirements.txt
python3 trading_eval/test_trading_eval.py
python3 scripts/freeze_manifest.py --verify
```

Yahoo and SEC market data require network access and no API key. Set `SEC_USER_AGENT` to identify your research project and a monitored contact when fetching EDGAR data. First-time bar and SEC cache fills can take time. To form a cohort after the close with an authenticated Codex CLI:

```bash
python3 scripts/run_cohort.py --top-k 15 --backend codex --effort low --depth standard --workers 3
```

For DeepSeek, install the optional SDK with `python3 -m pip install openai`, set `DEEPSEEK_API_KEY`, and run `python3 scripts/run_cohort.py --backend deepseek`. The model defaults to `deepseek-flash`. To select `deepseek-v4-pro`, use `DEEPSEEK_MODEL` or `--model` (which takes precedence). Set `DEEPSEEK_BASE_URL` to override `https://api.deepseek.com`.

The **Scheduled DeepSeek Cohort** workflow runs at 21:47 UTC Monday–Friday and retries at 03:17, 08:17 and 11:17 UTC Tuesday–Saturday. Set the repository Actions secrets `DEEPSEEK_API_KEY` and `SEC_USER_AGENT` and allow the workflow to push cohort artifacts. Before a new evaluation, the workflow checks the latest completed US session and retries lagging Yahoo histories using explicit dates. If SPY, QQQ or at least 100 current equities are unavailable, early attempts warn and defer. The final retry and normal manual runs fail on missing data. A fresh evaluation must start before 09:15 ET on the next trading day. Only manual dispatch can override the cutoff with `allow_late`. [Cohort workflow](.github/workflows/run_cohort.yml)

The runner refreshes bars, checks the PIT cache, generates a holdings-free signal, and archives the five-role adjudication under `cohorts/<asof>/`. Each public trace includes the hashed evidence packet. Report snapshot paths point to that trace, where the digest identifies the matching packet. Rerunning a frozen date keeps its original decisions and refreshes the scoreboard. Commit and push the finished cohort before the entry deadline to establish public availability. [Timestamp and scoring rules](PROTOCOL.md)

The `codex`, `claude` and `gemini` backends use their respective installed, authenticated CLIs. For `openai`, install the optional `openai` Python package and set `OPENAI_API_KEY` and `OPENAI_MODEL`. For an offline rehearsal, use a separate checkout with populated public bar and PIT caches and run the following command. The mock judge reads cached bars, marks unavailable external evidence explicitly and exercises the reporting pipeline. The test suite includes a fully synthetic rehearsal that needs no cache setup.

```bash
python3 scripts/run_cohort.py --backend mock --skip-bars-refresh --skip-pit-refresh --no-timestamp
```

For private signal exploration, `python3 trading_eval/us_quant.py --held US.AAPL` accepts explicit symbols. Alternatively pass `--watchlist FILE` with JSON such as `{"symbols":[{"code":"US.AAPL","role":"watch"}]}`. Only the holdings-free cohort runner produces public benchmark artifacts.

## 中文摘要

本项目检验五角色证据评审能否改善美股量化选股。历史量化 Top-6 累计净收益为 +112.9%，低于 SPY 和股票池等权；固定股票池存在幸存者偏差。前瞻基准冻结同批候选、证据和裁决，按下个交易日开盘前的公开记录比较三道共识门。离线测试无需 API 密钥或账户。 [评测协议](PROTOCOL.md) · [前瞻计分板](SHADOW_SCOREBOARD.md)

## License and disclaimer

Research & evaluation benchmark only, not investment advice. [MIT License](LICENSE)


## Offline citation audit

For the ten DeepSeek cohorts dated 2026-12-10 through 2026-12-24, 30 late records remain excluded. Among the 120 eligible decisions, 76 completed and 44 failed. The [diagnostic index](docs/citation_audit.json) lists each failure without changing the scoreboard.

| Saved diagnostic | Count |
|---|---:|
| Inline and listed IDs differed, with all reported IDs present in the packet | 27 |
| At least one reported ID was absent from the packet | 7 |
| A risk item lacked a reference | 10 |

Run `python scripts/audit_citations.py` to compare the public traces with the shadow log. Run `python scripts/test_citation_audit.py` to reproduce the fixed checks. No network, API key or market-data refresh is required after installing the project dependencies.

The candidate schema limits listed IDs to each packet and checks risk and catalyst text for references or the existing missing-information marker. The frozen validator still checks equality between inline and listed IDs. The tests verify 529 retained role outputs. Failed responses were not retained, so the negative tests use 44 synthetic mutations paired with the original packets. These checks cannot establish a lower live failure rate or the truth of a cited claim.

The scheduled runner, logged decisions, prompts, scoring rules and protocol hashes are unchanged. Adopting new constraints in prospective cohorts requires a new protocol version.
