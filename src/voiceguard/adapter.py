from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from voiceguard.models import CallRecord, CallTurn, Speaker, ToolCall


def _parse_speaker(raw: str) -> Speaker:
    normalized = raw.strip().lower()
    if normalized in {"agent", "assistant", "bot", "ai"}:
        return Speaker.AGENT
    if normalized in {"customer", "user", "caller", "borrower", "human"}:
        return Speaker.CUSTOMER
    return Speaker.SYSTEM


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        cleaned = raw.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    return datetime.now(timezone.utc)


def normalize_call(raw: dict[str, Any] | CallRecord) -> CallRecord:
    """Convert heterogeneous call payloads into the canonical CallRecord schema."""
    if isinstance(raw, CallRecord):
        return raw

    if "turns" in raw and isinstance(raw["turns"], list):
        turns: list[CallTurn] = []
        for idx, item in enumerate(raw["turns"]):
            tools = [ToolCall(**tc) for tc in item.get("tool_calls", [])]
            turns.append(
                CallTurn(
                    turn_idx=item.get("turn_idx", idx),
                    speaker=_parse_speaker(str(item.get("speaker", "agent"))),
                    text=str(item.get("text", "")),
                    asr_confidence=float(item.get("asr_confidence", 1.0)),
                    timestamp_offset_sec=float(item.get("timestamp_offset_sec", idx * 5.0)),
                    tool_calls=tools,
                )
            )
        return CallRecord(
            call_id=str(raw.get("call_id", "unknown-call")),
            direction=raw.get("direction", "outbound"),
            started_at=_parse_timestamp(raw.get("started_at")),
            domain=str(raw.get("domain", "lending")),
            crm_facts=dict(raw.get("crm_facts", {})),
            turns=turns,
            metadata=dict(raw.get("metadata", {})),
        )

    if "messages" in raw and isinstance(raw["messages"], list):
        turns = [
            CallTurn(
                turn_idx=idx,
                speaker=_parse_speaker(str(msg.get("role", "user"))),
                text=str(msg.get("content", "")),
                asr_confidence=float(msg.get("asr_confidence", 1.0)),
                timestamp_offset_sec=float(idx * 5.0),
            )
            for idx, msg in enumerate(raw["messages"])
        ]
        return CallRecord(
            call_id=str(raw.get("id", raw.get("call_id", "msg-call"))),
            direction=raw.get("direction", "outbound"),
            started_at=_parse_timestamp(raw.get("started_at", raw.get("created_at"))),
            domain=str(raw.get("domain", "lending")),
            crm_facts=dict(raw.get("crm_facts", raw.get("context", {}))),
            turns=turns,
            metadata=dict(raw.get("metadata", {})),
        )

    if "transcript" in raw and isinstance(raw["transcript"], str):
        lines = [line.strip() for line in raw["transcript"].splitlines() if line.strip()]
        turns = []
        for idx, line in enumerate(lines):
            if ":" in line:
                prefix, body = line.split(":", 1)
                speaker = _parse_speaker(prefix)
                text = body.strip()
            else:
                speaker = Speaker.AGENT if idx % 2 == 0 else Speaker.CUSTOMER
                text = line
            turns.append(
                CallTurn(
                    turn_idx=idx,
                    speaker=speaker,
                    text=text,
                    timestamp_offset_sec=float(idx * 5.0),
                )
            )
        return CallRecord(
            call_id=str(raw.get("call_id", "text-call")),
            direction=raw.get("direction", "outbound"),
            started_at=_parse_timestamp(raw.get("started_at")),
            domain=str(raw.get("domain", "lending")),
            crm_facts=dict(raw.get("crm_facts", {})),
            turns=turns,
            metadata=dict(raw.get("metadata", {})),
        )

    raise ValueError("Unsupported call payload format: expected 'turns', 'messages', or 'transcript'.")
