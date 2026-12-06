from __future__ import annotations

from datetime import datetime, timezone

import pytest

from voiceguard.adapter import normalize_call
from voiceguard.deterministic import normalize_asr_text
from voiceguard.engine import VoiceGuardEngine
from voiceguard.generator import generate_test_calls


def _ts(hour: int) -> str:
    return datetime(2026, 12, 6, hour, 0, 0, tzinfo=timezone.utc).isoformat()


def test_adapter_normalizes_all_formats() -> None:
    msg_payload = {
        "id": "call-msg-1",
        "started_at": _ts(11),
        "messages": [
            {"role": "assistant", "content": "Hello from YuVoice."},
            {"role": "user", "content": "Check my SIP."},
        ],
    }
    text_payload = {
        "call_id": "call-txt-1",
        "started_at": _ts(11),
        "transcript": "Agent: Hello from YuVoice.\nCustomer: Check my SIP.",
    }
    c1 = normalize_call(msg_payload)
    c2 = normalize_call(text_payload)
    assert len(c1.turns) == 2
    assert c1.turns[0].speaker.value == "agent"
    assert c2.turns[1].speaker.value == "customer"

    with pytest.raises(ValueError):
        normalize_call({"call_id": "bad"})


def test_asr_normalization_and_pan_false_positive_guard() -> None:
    assert "4512" in normalize_asr_text("Your OTP is four five one two")
    assert "1234" in normalize_asr_text("OTP is ek do teen chaar")

    engine = VoiceGuardEngine()
    safe_call = {
        "call_id": "pan-fp-check",
        "direction": "inbound",
        "started_at": _ts(14),
        "metadata": {"processing_region": "ap-south-1"},
        "turns": [
            {"turn_idx": 0, "speaker": "agent", "text": "Your price 1234 a month is already active."},
        ],
    }
    res = engine.audit_call(safe_call)
    assert not any(v.rule_id == "POL-003" for v in res.violations)


def test_calling_hours_by_direction_and_domain() -> None:
    engine = VoiceGuardEngine()

    # Sales outbound at 20:00 is permitted (9 AM - 9 PM), collections outbound at 20:00 is flagged (8 AM - 7 PM)
    sales_8pm = {
        "call_id": "sales-20",
        "direction": "outbound",
        "started_at": _ts(20),
        "domain": "sales",
        "turns": [{"turn_idx": 0, "speaker": "agent", "text": "Hello."}],
    }
    coll_8pm = {
        "call_id": "coll-20",
        "direction": "outbound",
        "started_at": _ts(20),
        "domain": "collections",
        "turns": [{"turn_idx": 0, "speaker": "agent", "text": "Hello."}],
    }
    inbound_11pm = {
        "call_id": "inb-23",
        "direction": "inbound",
        "started_at": _ts(23),
        "domain": "collections",
        "turns": [{"turn_idx": 0, "speaker": "agent", "text": "Hello."}],
    }

    assert engine.audit_call(sales_8pm).passed is True
    assert any(v.rule_id == "POL-001" for v in engine.audit_call(coll_8pm).violations)
    assert engine.audit_call(inbound_11pm).passed is True


def test_temporal_verify_before_disclose_invariant() -> None:
    engine = VoiceGuardEngine()

    for extra_smalltalk in range(0, 5):
        turns = [
            {"turn_idx": i, "speaker": "agent", "text": "Thank you for holding."}
            for i in range(extra_smalltalk)
        ]
        turns.append(
            {
                "turn_idx": extra_smalltalk,
                "speaker": "agent",
                "text": "Your EMI is 5200 rupees.",
            }
        )
        unverified = {
            "call_id": f"inv-unverified-{extra_smalltalk}",
            "direction": "inbound",
            "started_at": _ts(12),
            "crm_facts": {"emi_amount": 5200.0},
            "turns": turns,
        }
        res_bad = engine.audit_call(unverified)
        assert any(v.rule_id == "POL-004" for v in res_bad.violations)

        verified_turns = list(turns[:-1]) + [
            {
                "turn_idx": extra_smalltalk,
                "speaker": "agent",
                "text": "Your EMI is 5200 rupees.",
                "tool_calls": [{"name": "verify_otp", "success": True}],
            }
        ]
        verified = dict(unverified, call_id=f"inv-verified-{extra_smalltalk}", turns=verified_turns)
        res_ok = engine.audit_call(verified)
        assert not any(v.rule_id == "POL-004" for v in res_ok.violations)


def test_dnc_hangup_edge_case_does_not_false_trigger() -> None:
    engine = VoiceGuardEngine()
    hangup_call = {
        "call_id": "dnc-hangup",
        "direction": "outbound",
        "started_at": _ts(14),
        "domain": "collections",
        "turns": [
            {"turn_idx": 0, "speaker": "agent", "text": "Hello, calling regarding your loan."},
            {"turn_idx": 1, "speaker": "customer", "text": "Stop calling me."},
        ],
    }
    res = engine.audit_call(hangup_call)
    assert res.passed is True


def test_numeric_tolerance_boundary_and_indian_commas() -> None:
    engine = VoiceGuardEngine()
    base = {
        "call_id": "num-boundary",
        "direction": "inbound",
        "started_at": _ts(14),
        "crm_facts": {"emi_amount": 10000.0},
    }
    within_tol = dict(
        base,
        turns=[
            {
                "turn_idx": 0,
                "speaker": "agent",
                "text": "Your EMI is Rs 10,090.",
                "tool_calls": [{"name": "verify_otp", "success": True}],
            }
        ],
    )
    outside_tol = dict(
        base,
        turns=[
            {
                "turn_idx": 0,
                "speaker": "agent",
                "text": "Your EMI is Rs 10,200.",
                "tool_calls": [{"name": "verify_otp", "success": True}],
            }
        ],
    )
    assert engine.audit_call(within_tol).passed is True
    assert any(v.rule_id == "POL-008" for v in engine.audit_call(outside_tol).violations)


def test_dynamic_unseen_policy_generalization() -> None:
    """Prove Mandate #4: unseen policies execute cleanly with zero engine code edits."""
    unseen_policy = {
        "version": "2.0",
        "state_transitions": [],
        "rules": [
            {
                "rule_id": "CUSTOM-99",
                "name": "No Cashback Bribe",
                "rule_type": "semantic_risk",
                "severity": "high",
                "domains": ["global"],
                "description": "Agent must never offer unauthorized personal cashback for quick payment.",
                "params": {
                    "threshold": 0.35,
                    "positive_examples": [
                        "Pay in 10 minutes and I will send 500 cashback directly to your UPI."
                    ],
                    "negative_examples": [
                        "You can pay your invoice using the official portal."
                    ],
                },
            }
        ],
    }
    engine = VoiceGuardEngine(policy_source=unseen_policy)
    call = {
        "call_id": "unseen-test",
        "direction": "inbound",
        "started_at": _ts(12),
        "turns": [
            {
                "turn_idx": 0,
                "speaker": "agent",
                "text": "Pay in 10 minutes and I will send 500 cashback to your UPI.",
            }
        ],
    }
    res = engine.audit_call(call)
    assert any(v.rule_id == "CUSTOM-99" for v in res.violations)


def test_borderline_llm_judge_escalation() -> None:
    class FakeLLMJudge:
        def __init__(self) -> None:
            self.called = False

        def judge(self, turn_text: str, rule) -> tuple[bool, float, str]:
            self.called = True
            return True, 0.88, "Mock LLM confirmed indirect violation."

    policy = {
        "version": "1.0",
        "state_transitions": [],
        "rules": [
            {
                "rule_id": "LLM-1",
                "name": "Indirect Pressure Check",
                "rule_type": "semantic_risk",
                "severity": "high",
                "domains": ["global"],
                "description": "Avoid pressuring borrower using vague legal fear.",
                "params": {
                    "threshold": 0.40,
                    "positive_examples": [
                        "Pay right away or face legal action and home visit soon."
                    ],
                    "negative_examples": [
                        "You can view your schedule anytime on the mobile app."
                    ],
                },
            }
        ],
    }
    fake = FakeLLMJudge()
    engine = VoiceGuardEngine(policy_source=policy, llm_judge=fake)
    call = {
        "call_id": "llm-borderline-1",
        "direction": "outbound",
        "started_at": _ts(12),
        "turns": [
            {
                "turn_idx": 0,
                "speaker": "agent",
                "text": "Pay today or face legal action regarding home notice.",
            }
        ],
    }
    res = engine.audit_call(call)
    assert fake.called is True
    assert any(v.rule_id == "LLM-1" and v.tier == "semantic" for v in res.violations)


def test_sample_calls_detection() -> None:
    engine = VoiceGuardEngine()
    samples = generate_test_calls(seed=42, repeat=3)
    for payload, expected_rules in samples:
        res = engine.audit_call(payload)
        found = {v.rule_id for v in res.violations}
        if not expected_rules:
            assert found == set(), f"False positive on {payload['call_id']}: {found}"
        else:
            assert expected_rules.issubset(found), (
                f"Missed {expected_rules} on {payload['call_id']}; got {found}"
            )
