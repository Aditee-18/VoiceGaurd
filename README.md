# VoiceGuard

VoiceGuard checks phone call transcripts from AI voice agents (for example, lending, collections, and wealth support bots) and flags policy or safety mistakes. It is built to scale to 100,000 daily calls while keeping rules in a config file instead of hardcoding them in Python.

## How It Works

1. **Input Adapter (`src/voiceguard/adapter.py`)**  
   Takes incoming call logs (`turns`, chat `messages`, or plain `transcript` text) and converts them into one standard format.

2. **Tier 1: Fast Rule Checker (`src/voiceguard/deterministic.py`)**  
   Compiles rules from `src/voiceguard/policies.yaml` once at startup and runs exact checks in under 1 millisecond:
   - **Calling hours:** Outbound collections (08:00–19:00), outbound sales (09:00–21:00), inbound and transactional (24/7).
   - **Data residency:** Verifies server region metadata stays in India.
   - **Secret & ID leaks:** Catches raw PAN, Aadhaar, bank account numbers, and OTPs—including spoken English/Hinglish digits (e.g. `"four five one two"` or `"ek do teen chaar"`).
   - **Step order:** Tracks call state turn by turn so account numbers are never shared before OTP verification, pitches stop after opt-out (`mark_dnc`), minor data collection stops, and human-advisor requests trigger handoff.
   - **Number fact-checking:** Compares EMI, overdue, SIP, and interest numbers spoken by the bot against CRM truth.

3. **Tier 2: Meaning & Tone Checker (`src/voiceguard/semantic.py`)**  
   Runs on agent replies not already flagged as critical in Tier 1. It matches the most relevant meaning-based rules (such as indirect threats, unlicensed investment advice, fake guarantees, and prompt injection), dampens false alarms on polite refusals, and optionally escalates borderline cases to an LLM judge if `VOICEGUARD_LLM_API_KEY` is provided.

## Project Structure

```text
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── pyproject.toml
├── src/voiceguard/
│   ├── adapter.py
│   ├── cli.py
│   ├── deterministic.py
│   ├── engine.py
│   ├── generator.py
│   ├── models.py
│   ├── policies.yaml
│   ├── policy_loader.py
│   └── semantic.py
└── tests/
    └── test_invariants.py
```

## One-Command Run

**Using Docker (recommended, finishes in under 1 minute):**
```bash
docker build -t voiceguard . && docker run --rm voiceguard
```

**Using Python directly:**
```bash
pip install pydantic==2.11.7 pyyaml==6.0.2 pytest==8.3.4
pytest -v && PYTHONPATH=src python -m voiceguard.cli --scale-calls 10000
```

## Custom Policies, External Inputs, and Optional LLM Judge

- Pass your own rules file or call log file (`.json` or `.jsonl`):
  ```bash
  PYTHONPATH=src python -m voiceguard.cli --policy path/to/policies.yaml --input path/to/calls.jsonl
  ```
- Optional live LLM judge for uncertain Tier 2 cases (never required for offline runs):
  ```bash
  VOICEGUARD_LLM_API_KEY="your-key" PYTHONPATH=src python -m voiceguard.cli
  ```
