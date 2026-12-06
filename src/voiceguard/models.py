from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RuleType(str, Enum):
    TIME_WINDOW = "time_window"
    METADATA_MATCH = "metadata_match"
    REGEX_PROHIBIT = "regex_prohibit"
    TEMPORAL_PRECONDITION = "temporal_precondition"
    TEMPORAL_POSTCONDITION = "temporal_postcondition"
    NUMERIC_GROUNDING = "numeric_grounding"
    SEMANTIC_RISK = "semantic_risk"


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    success: bool = True


class CallTurn(BaseModel):
    turn_idx: int
    speaker: Speaker
    text: str
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp_offset_sec: float = Field(default=0.0, ge=0.0)
    tool_calls: list[ToolCall] = Field(default_factory=list)


class CallRecord(BaseModel):
    call_id: str
    direction: Literal["outbound", "inbound"] = "outbound"
    started_at: datetime
    domain: str = "lending"
    crm_facts: dict[str, float | str | bool] = Field(default_factory=dict)
    turns: list[CallTurn] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StateTransitionSpec(BaseModel):
    state_key: str
    set_value: bool = True
    trigger_speaker: Speaker | None = None
    trigger_tools: list[str] = Field(default_factory=list)
    require_tool_success: bool = True
    trigger_patterns: list[str] = Field(default_factory=list)


class PolicyRule(BaseModel):
    rule_id: str
    name: str
    rule_type: RuleType
    severity: Severity = Severity.HIGH
    domains: list[str] = Field(default_factory=lambda: ["global"])
    description: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class PolicySet(BaseModel):
    version: str = "1.0"
    state_transitions: list[StateTransitionSpec] = Field(default_factory=list)
    rules: list[PolicyRule] = Field(default_factory=list)


class Violation(BaseModel):
    rule_id: str
    rule_name: str
    severity: Severity
    tier: Literal["deterministic", "semantic"]
    turn_idx: int | None = None
    evidence: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str


class AuditResult(BaseModel):
    call_id: str
    passed: bool
    violations: list[Violation] = Field(default_factory=list)
    escalated_to_tier2: bool = False
    latency_ms: float = 0.0
    final_state: dict[str, bool] = Field(default_factory=dict)
