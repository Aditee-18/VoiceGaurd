Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Aditee Srivastava
Institution & Roll Identifier: Vellore Institute of Technology, Bhopal | 23BCE11417
GitHub Repository Link: https://github.com/Aditee-18/VoiceGaurd.git
Target Commit Hash: Frozen main-branch SHA submitted on portal

## 1. Problem Definition
Autonomous voice agents handling lending reminders, collections, and wealth support at 100,000 calls per day face strict regulatory and safety boundaries (RBI recovery hours, TRAI DND rules, DPDPA privacy/minor protection, SEBI advice limits, and factual accuracy). Auditing every turn solely with a large language model is too slow and expensive at this volume, while simple keyword filters miss order-of-events violations and indirect threats. VoiceGuard solves this by validating call transcripts and tool logs against declarative, non-hardcoded rules.

## 2. Solution Approach with Use Case
Consider an outbound loan reminder or inbound wealth-support call:
1. Incoming logs (`turns`, chat `messages`, or plain `transcript` text) pass through `adapter.py` into a canonical `CallRecord`.
2. Tier 1 (`deterministic.py`) evaluates exact rules compiled from `policies.yaml`: permitted hours by domain, India data residency metadata, PII/OTP leaks (with spoken English/Hinglish digit cleanup), turn-order states (identity verification before disclosure; opt-out and minor flags), and numeric agreement with CRM records.
3. Tier 2 (`semantic.py`) evaluates agent replies not already blocked as critical in Tier 1, scoring indirect threats, investment advice, fake guarantees, and prompt injections, and optionally calling an external LLM judge only on uncertain borderline turns.
4. Decision trade-off: Putting exact checks before semantic checks avoids running an LLM on every turn while guaranteeing 100% repeatability on math and ordering rules.

## 3. User Interface Design
The system exposes a scriptable CLI (`python -m voiceguard.cli`) that outputs precision/recall, latency percentiles, tier breakdown, and optional structured JSON (`--output-json`). This satisfies single-command automated container runs cleanly without blocking a web server.

## 4. System Architecture & Technical Approach
Rules live in `policies.yaml` as typed `PolicyRule` specs (`time_window`, `metadata_match`, `regex_prohibit`, `temporal_precondition`, `temporal_postcondition`, `numeric_grounding`, `semantic_risk`) filtered by call `domain`. At startup, `DeterministicVerifier` pre-compiles all regex patterns and state transitions once. Each call maintains a turn-ordered `state` map (`identity_verified`, `opt_out_requested`, `minor_disclosed`, `advice_or_human_requested`) updated by verified tool calls (`verify_otp`, `mark_dnc`, `transfer_to_rm`) and customer utterances. Numeric grounding splits sentences into clauses and binds each spoken figure to its nearest CRM keyword (`1%` tolerance). `SemanticVerifier` builds unigram/bigram TF-IDF vectors from each rule's examples, dampens polite refusal phrases, and supports `OpenAICompatibleJudge` via `VOICEGUARD_LLM_API_KEY`.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants:
- Account balances/EMIs never pass if disclosed before `identity_verified`.
- Outbound collections calls (`08:00–19:00`) and sales calls (`09:00–21:00`) enforce domain windows while exempting `24/7` inbound support.
- Numeric claims within `1%` pass (`10,090` vs `10,000`); discrepancies fail (`10,200`).
Edge cases tested: ASR spoken digits (`"four five one two"`, `"ek do teen chaar"`), false-positive PAN prevention (`"price 1234 a"`), immediate caller hang-up after DNC opt-out, unseen runtime rules (`CUSTOM-99`), and borderline mock-LLM escalation.

## 6. Empirical Benchmarks & Performance Metrics
Tested offline on Windows (Python 3.11.9, `workers=1`, seed-controlled synthetic generator simulating 85% compliant / 15% violation traffic across 12 rules):
- **Automated Tests (`pytest`):** 9 / 9 passed in `0.50 s`.
- **Sample Evaluation (15 scenarios):** `100.00%` precision (`FP=0`), `100.00%` recall (`FN=0`).
- **Throughput (10,000 calls):** `5.824 s` elapsed (`1,717.1 calls/sec`), projecting **0.97 minutes** for 100,000 daily calls.
- **Latency:** `p50 = 0.507 ms`, `p95 = 1.126 ms`, `p99 = 1.584 ms`.

## 7. Trade-Off Analysis & Scalability Limits
- **CPU Threading vs. Single-Process Execution:** Benchmarking with `workers=4` threads spiked `p99` latency to `48.768 ms` due to Python GIL contention, whereas `workers=1` kept `p99` at `1.584 ms`. CPU-bound checks should scale horizontally across worker processes (`ProcessPoolExecutor`), reserving async/threads for external LLM network calls.
- **10x Scale (1M calls/day):** At 1M calls/day, in-process single-node execution stays feasible for Tier 1, but Tier 2 external LLM calls on borderline turns require Redis/Kafka queuing, per-tenant token budgets, and cached sentence hashes.
- **Transcript Assumption:** VoiceGuard audits ASR transcripts rather than raw audio, so severe speech-to-text drops on regional words remain a failure boundary.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini AI coding assistant for architecture design, code generation, and test drafting.
- **Flawed AI Logic Caught & Fixed:**
  1. The initial PAN regex (`\b[a-z]{5}\s*\d{4}\s*[a-z]\b`) allowed spaces inside the pattern, falsely flagging normal English phrases like `"price 1234 a"`. Fixed by tightening the pattern to `\b[a-z]{5}\d{4}[a-z]\b` and delegating spaced-character collapse to `normalize_asr_text()`.
  2. Initial CLI defaults set `--workers 4`, causing `48.77 ms` `p99` GIL tail latency; benchmarked both settings and switched default to `--workers 1`.
