# Pre-registered forward evaluation protocol

**Version 1.2 · US equities · first scheduled signal close 2026-12-09.** The primary hypothesis is that requiring both a quant BUY and an independent evidence-grounded BUY increases mean gross T+20 return per candidate over Quant-Only. Gate B, Gate C and matched SPY are pre-specified comparators. A negative difference counts against the hypothesis.

Version 1.2 adds the OpenAI-compatible `deepseek` backend for scheduled GitHub Actions cohorts. Each role requests `json_object` output and applies the same JSON Schema and evidence-grounding checks locally. Ranking, Layer 1 rules, five-role prompts, Gates A/B/C, scoring and timestamp rules carry forward from v1.1. Analyze cohorts separately by backend and model. Each v1.1 cohort retains its original `protocol_manifest_sha256`.

## Formation and evidence

Use the fixed equity list and sector mapping in `trading_eval/config.py`. At the v2 report date, 139 equities had at least 252 sessions and two had shorter histories. Membership in the mature track is recomputed at each close. Track 2 covers equities with fewer than 252 bars through peer valuation and IPO event windows. They receive no mature rank and do not enter the Top-K comparison.

1. Rank mature equities with LightGBM using adjusted price, volume, volatility and drawdown, SEC XBRL profitability, growth and valuation, VIX, TNX, DXY, sector ETFs and cross-sectional ranks. Join each reconstructed filing only when **filed < signal date**. The 20-session excess-return training label starts at the following open. Purge 21 sessions and check label end dates in both outer fitting and inner validation.
2. Use the latest completed SPY session as the signal date. Exclude the highest volatility quintile and take up to 15 BUY candidates by score, with symbol order breaking ties. Use no holdings. Freeze every selected name and source status. Market-data gaps and missing fundamentals remain visible in signal diagnostics and candidate evidence.
3. Layer 1 evaluates nine deterministic rules covering delisting or bankruptcy, regulatory actions, the earnings blackout, offerings, short interest, fundamental distress, earnings misses, clustered insider sales and incomplete data. The most severe rule determines PASS, WARN or VETO.
4. Layer 2 uses five TradingAgents-style roles at standard depth. Fundamental and news/sentiment analysts inform the bull and bear researchers. A risk judge then returns direction, confidence and six scores. Use only the frozen packet available before decision time. Cite actual `[EVIDENCE-ID]` values in each supported text field and list them in structured output. The validator checks ID existence and agreement with the list. It cannot establish that a citation entails a claim. Missing information is explicit. The prompt excludes a second vote on technical signals.
5. The first scheduled configuration uses the Codex CLI, low effort and standard depth. Record backend, model or CLI default, effort and depth. Stratify results by configuration. Fast and mock runs are diagnostic and ineligible for the primary claim.

## Frozen strategies and outcomes

| Strategy | Fraction of the capital reserved for each quant BUY |
|---|---|
| Quant-Only | 1 |
| Gate A · Strict AND | 1 for a judge BUY with confidence ≥ 0.55 and no Layer 1 VETO. Otherwise 0. |
| Gate B · Veto-Only | 1 for BUY or NEUTRAL with no Layer 1 VETO. Otherwise 0. |
| Gate C · Sizing | 1 for BUY, 0.5 for NEUTRAL, 0 for SELL. A Layer 1 VETO sets size to 0. |
| SPY | 1 invested in SPY at the same open, over the same observation window |

A failed adjudication leaves all three gates at zero. Retain the Quant-Only and SPY comparators. Reserve equal capital for every candidate, including skips, with zero return on idle cash. The primary effect is the paired Gate A minus Quant-Only mean per-candidate return at T+20. Report sample counts, pending observations, investment rates and rejected-name returns. Conditional win rates describe the invested subset. T+5, T+10 and triple-barrier outcomes are secondary. Candidate outcomes in the same cohort and overlapping horizons are dependent.

Enter at the next US session open. Fixed horizons exit at the open 5, 10 or 20 SPY sessions later. For the barrier outcome, take profit at +20%, stop at −15%, or exit at the 60th session close. Apply gaps first and take the stop if both barriers touch within one bar. Use exit-day SPY close for the barrier comparison. Missing entry or exit prices leave the observation pending. Forward returns are gross. The historical quant portfolio separately models fees, turnover and slippage.

## Time and publication

Each cohort **must be committed and pushed to the public repository before the next regular US equity open**. Both the final decision timestamp and public availability must precede `entry_date 09:30:00 America/New_York`. Record UTC and ET for the completed batch. Equality is late. The runner prints the scheduled deadline and the reviewer excludes late rows even before the entry bar arrives. The reviewer checks decision times. A reviewer of the public benchmark must also verify the hosting service's publication time independently. A local timestamp or Git author date alone cannot establish timely publication.

Git author and committer dates are locally configurable. For independent proof of existence, seal the baseline and each new cohort manifest with DigiCert RFC 3161 and the public OpenTimestamps calendars. Each cohort manifest commits to the exact log through that cohort. It records both `shadow_log_sha256` and `shadow_log_bytes`. Hash that many bytes from the beginning of the current log to audit the historical state.

Public eligibility requires the verified DigiCert UTC time **strictly before** the entry open as well as timely publication. The receipt summarizes the evidence. Verify the signature, TSA certificate chain, signer and file imprint from the binary reply. The local scoreboard uses recorded decision times, so independent audits must additionally compare the signed time and hosting-service publication time against the deadline. Preserve late proofs and exclude the cohort from public results. Offline rehearsals use `--no-timestamp`.

Run these commands from the repository root. Substitute the dated cohort manifest path to audit a cohort. The first line verifies the exact manifest and reports the signed UTC time. OpenSSL can also verify the binary reply directly. The final two commands upgrade the calendar proof once a Bitcoin attestation is available and verify the Bitcoin attestation using the standard OpenTimestamps client and a synced Bitcoin Core node.

```bash
python3 scripts/timestamp_proof.py verify protocol_manifest.json
openssl ts -verify -data protocol_manifest.json -in protocol_manifest.json.tsr -CApath /etc/ssl/certs
ots upgrade protocol_manifest.json.ots
ots verify protocol_manifest.json.ots
```

Immediately after submission the OTS proof can be pending. The Python verifier checks its format, file digest and commitment paths. Independent Bitcoin verification becomes possible after the calendar publishes a block attestation. Block inclusion provides an upper bound at block granularity. Use the signed RFC 3161 time for the exact pre-open comparison. Neither proof establishes public availability by itself. [OpenTimestamps verification](https://github.com/opentimestamps/opentimestamps-client)

Keep the decision log append-only. Publish the signal, every candidate decision and trace, hashes and scoreboard, including failed and losing cohorts. Retain late cohorts visibly and exclude them from eligible results. Never backfill a missed window, delete losses, or tune thresholds retroactively. For code changes, increment this protocol version and regenerate the manifest before a new cohort. Preserve prior version history and the manifest digest on every cohort.

The current-universe historical backtest has survivorship bias. LLM pretraining may contain outcomes of historical events, so evaluate LLM gates forward only. This is a research and evaluation benchmark, not investment advice.

## 中文摘要

v1.2 新增 OpenAI 兼容的 `deepseek` 后端，供 GitHub Actions 定时运行。各角色以 `json_object` 接收输出，在本地沿用相同的 JSON Schema 与证据引用校验。排名、第一层规则、五角色提示词、三道门、计分和时间戳规则沿用 v1.1。结果按后端和模型分层，v1.1 批次保留原有协议清单哈希。

主假设是严格双确认门能提高所有入选候选的 T+20 平均毛收益。量化模型只读取信号日前已申报的 SEC 基本面。九条规则与五角色评审分别检查风险和可引用的证据。比较同批候选的纯量化、严格双确认、仅否决、分档仓位和同期 SPY，跳过的候选收益按零计。每批决定和公开推送都必须早于下一交易日美东 09:30。DigiCert 签名时间也须早于开盘，每批清单封存当时整份日志的哈希及字节数；OTS 日历回执待上链后可独立核验。迟到记录保留并剔除，亏损批次不可删除，协议变更须升版。历史结果含幸存者偏差，语言模型只做前瞻评估。本项目仅供研究。
