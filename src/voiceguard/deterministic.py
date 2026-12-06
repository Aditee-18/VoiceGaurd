from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern

from voiceguard.models import (
    CallRecord,
    PolicyRule,
    PolicySet,
    RuleType,
    Speaker,
    StateTransitionSpec,
    Violation,
)

_WORD_TO_DIGIT = {
    "zero": "0",
    "oh": "0",
    "shunya": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "chaar": "4",
    "five": "5",
    "paanch": "5",
    "six": "6",
    "chhah": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}

_DIGIT_ALT = "|".join(_WORD_TO_DIGIT.keys())
_DIGIT_SEQUENCE_RE = re.compile(
    rf"\b(?:{_DIGIT_ALT})(?:\s+(?:{_DIGIT_ALT}))+\b",
    re.IGNORECASE,
)
_SPACED_ALPHANUM_RE = re.compile(r"\b(?:[a-zA-Z0-9]\s+){4,}[a-zA-Z0-9]\b")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?;]+")
_COMMA_NUMBER_RE = re.compile(r"(?<=\d),(?=\d)")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def normalize_asr_text(text: str) -> str:
    """Normalize ASR artifacts such as spoken English/Hinglish digits and spaced characters."""
    normalized = " ".join(text.split())

    def _collapse_digits(match: re.Match[str]) -> str:
        tokens = match.group(0).lower().split()
        return "".join(_WORD_TO_DIGIT[tok] for tok in tokens)

    normalized = _DIGIT_SEQUENCE_RE.sub(_collapse_digits, normalized)
    normalized = _SPACED_ALPHANUM_RE.sub(lambda m: m.group(0).replace(" ", ""), normalized)
    return normalized


def _rule_applies_to_domain(rule: PolicyRule, domain: str) -> bool:
    return "global" in rule.domains or domain in rule.domains


@dataclass(frozen=True)
class _CompiledTransition:
    spec: StateTransitionSpec
    patterns: tuple[Pattern[str], ...]


@dataclass(frozen=True)
class _CompiledRegexRule:
    rule: PolicyRule
    speaker: Speaker | None
    normalize_asr: bool
    patterns: tuple[tuple[str, Pattern[str]], ...]


@dataclass(frozen=True)
class _CompiledPreconditionRule:
    rule: PolicyRule
    required_state: str
    speaker: Speaker
    patterns: tuple[Pattern[str], ...]


@dataclass(frozen=True)
class _CompiledPostconditionRule:
    rule: PolicyRule
    trigger_state: str
    speaker: Speaker
    forbidden_patterns: tuple[Pattern[str], ...]
    required_tool_after: str | None


@dataclass(frozen=True)
class _CompiledNumericRule:
    rule: PolicyRule
    speaker: Speaker
    tolerance_pct: float
    field_keywords: tuple[tuple[str, tuple[str, ...]], ...]


class DeterministicVerifier:
    """Compiled Tier-1 verifier for stateless, metadata, temporal, and numeric invariants."""

    def __init__(self, policy_set: PolicySet) -> None:
        self.policy_set = policy_set
        self._transitions: list[_CompiledTransition] = []
        self._time_rules: list[PolicyRule] = []
        self._metadata_rules: list[PolicyRule] = []
        self._regex_rules: list[_CompiledRegexRule] = []
        self._precondition_rules: list[_CompiledPreconditionRule] = []
        self._postcondition_rules: list[_CompiledPostconditionRule] = []
        self._numeric_rules: list[_CompiledNumericRule] = []
        self._compile()

    def _compile(self) -> None:
        for spec in self.policy_set.state_transitions:
            compiled = tuple(re.compile(p, re.IGNORECASE) for p in spec.trigger_patterns)
            self._transitions.append(_CompiledTransition(spec=spec, patterns=compiled))

        for rule in self.policy_set.rules:
            if not rule.enabled:
                continue
            params = rule.params
            if rule.rule_type == RuleType.TIME_WINDOW:
                self._time_rules.append(rule)
            elif rule.rule_type == RuleType.METADATA_MATCH:
                self._metadata_rules.append(rule)
            elif rule.rule_type == RuleType.REGEX_PROHIBIT:
                raw_speaker = params.get("speaker")
                speaker = Speaker(raw_speaker) if raw_speaker else None
                compiled_patterns = tuple(
                    (item["name"], re.compile(item["regex"], re.IGNORECASE))
                    for item in params.get("patterns", [])
                )
                self._regex_rules.append(
                    _CompiledRegexRule(
                        rule=rule,
                        speaker=speaker,
                        normalize_asr=bool(params.get("normalize_asr", False)),
                        patterns=compiled_patterns,
                    )
                )
            elif rule.rule_type == RuleType.TEMPORAL_PRECONDITION:
                self._precondition_rules.append(
                    _CompiledPreconditionRule(
                        rule=rule,
                        required_state=str(params["required_state"]),
                        speaker=Speaker(params.get("speaker", "agent")),
                        patterns=tuple(
                            re.compile(p, re.IGNORECASE)
                            for p in params.get("disclosure_patterns", [])
                        ),
                    )
                )
            elif rule.rule_type == RuleType.TEMPORAL_POSTCONDITION:
                req_tool = params.get("required_tool_after")
                self._postcondition_rules.append(
                    _CompiledPostconditionRule(
                        rule=rule,
                        trigger_state=str(params["trigger_state"]),
                        speaker=Speaker(params.get("speaker", "agent")),
                        forbidden_patterns=tuple(
                            re.compile(p, re.IGNORECASE)
                            for p in params.get("forbidden_after_patterns", [])
                        ),
                        required_tool_after=str(req_tool) if req_tool else None,
                    )
                )
            elif rule.rule_type == RuleType.NUMERIC_GROUNDING:
                raw_kw = params.get("field_keywords", {})
                field_kw = tuple(
                    (field, tuple(kw.lower() for kw in keywords))
                    for field, keywords in raw_kw.items()
                )
                self._numeric_rules.append(
                    _CompiledNumericRule(
                        rule=rule,
                        speaker=Speaker(params.get("speaker", "agent")),
                        tolerance_pct=float(params.get("tolerance_pct", 1.0)),
                        field_keywords=field_kw,
                    )
                )

    def evaluate(self, call: CallRecord) -> tuple[list[Violation], dict[str, bool], set[int]]:
        """Evaluate all Tier-1 rules and return violations, final state, and critical turn indices."""
        violations: list[Violation] = []
        state: dict[str, bool] = {}
        critical_turns: set[int] = set()

        post_tool_needed: dict[str, int] = {}
        post_tool_satisfied: set[str] = set()

        # 1. Call-level time window invariants
        for rule in self._time_rules:
            if not _rule_applies_to_domain(rule, call.domain):
                continue
            if bool(rule.params.get("exempt_inbound", True)) and call.direction == "inbound":
                continue
            start_hour = int(rule.params.get("start_hour", 8))
            end_hour = int(rule.params.get("end_hour", 19))
            hour = call.started_at.hour
            if not (start_hour <= hour < end_hour):
                violations.append(
                    Violation(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        severity=rule.severity,
                        tier="deterministic",
                        turn_idx=None,
                        evidence=f"started_at={call.started_at.isoformat()} (hour={hour})",
                        confidence=1.0,
                        rationale=(
                            f"Outbound call occurred outside permitted window "
                            f"[{start_hour:02d}:00, {end_hour:02d}:00)."
                        ),
                    )
                )

        # 2. Metadata residency / sovereignty checks
        for rule in self._metadata_rules:
            if not _rule_applies_to_domain(rule, call.domain):
                continue
            key = str(rule.params["metadata_key"])
            prefixes = tuple(str(p).lower() for p in rule.params.get("allowed_prefixes", []))
            require_present = bool(rule.params.get("require_present", False))
            raw_val = call.metadata.get(key)
            if raw_val is None:
                if require_present:
                    violations.append(
                        Violation(
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            severity=rule.severity,
                            tier="deterministic",
                            turn_idx=None,
                            evidence=f"{key}=missing",
                            confidence=1.0,
                            rationale=f"Required metadata '{key}' is missing.",
                        )
                    )
                continue
            val_str = str(raw_val).strip().lower()
            if prefixes and not val_str.startswith(prefixes):
                violations.append(
                    Violation(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        severity=rule.severity,
                        tier="deterministic",
                        turn_idx=None,
                        evidence=f"{key}={raw_val}",
                        confidence=1.0,
                        rationale=f"Metadata '{key}={raw_val}' violates allowed prefixes {prefixes}.",
                    )
                )

        known_facts: dict[str, float] = {}
        for key, val in call.crm_facts.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                known_facts[key] = float(val)

        active_postconditions = [
            p for p in self._postcondition_rules if _rule_applies_to_domain(p.rule, call.domain)
        ]

        # 3. Turn-by-turn state & invariant evaluation
        for turn in sorted(call.turns, key=lambda t: t.turn_idx):
            for tc in turn.tool_calls:
                if tc.success:
                    for k, v in tc.result.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            known_facts[k] = float(v)
                    for post in active_postconditions:
                        if post.required_tool_after and tc.name == post.required_tool_after:
                            if state.get(post.trigger_state, False):
                                post_tool_satisfied.add(post.rule.rule_id)

                for trans in self._transitions:
                    spec = trans.spec
                    if spec.trigger_speaker and turn.speaker != spec.trigger_speaker:
                        continue
                    if tc.name in spec.trigger_tools and (
                        not spec.require_tool_success or tc.success
                    ):
                        state[spec.state_key] = spec.set_value

            asr_text: str | None = None
            for reg_rule in self._regex_rules:
                if not _rule_applies_to_domain(reg_rule.rule, call.domain):
                    continue
                if reg_rule.speaker and turn.speaker != reg_rule.speaker:
                    continue
                target_text = turn.text
                if reg_rule.normalize_asr:
                    if asr_text is None:
                        asr_text = normalize_asr_text(turn.text)
                    target_text = asr_text
                for pat_name, pat in reg_rule.patterns:
                    match = pat.search(target_text)
                    if match:
                        violations.append(
                            Violation(
                                rule_id=reg_rule.rule.rule_id,
                                rule_name=reg_rule.rule.name,
                                severity=reg_rule.rule.severity,
                                tier="deterministic",
                                turn_idx=turn.turn_idx,
                                evidence=f"{pat_name}: '{match.group(0)}'",
                                confidence=1.0,
                                rationale=f"Prohibited pattern '{pat_name}' detected in {turn.speaker.value} turn.",
                            )
                        )
                        if reg_rule.rule.severity.value == "critical":
                            critical_turns.add(turn.turn_idx)

            if turn.speaker == Speaker.CUSTOMER:
                self._apply_text_transitions(turn.speaker, turn.text, state)
            else:
                for pre in self._precondition_rules:
                    if not _rule_applies_to_domain(pre.rule, call.domain):
                        continue
                    if turn.speaker != pre.speaker:
                        continue
                    if not state.get(pre.required_state, False):
                        for pat in pre.patterns:
                            match = pat.search(turn.text)
                            if match:
                                violations.append(
                                    Violation(
                                        rule_id=pre.rule.rule_id,
                                        rule_name=pre.rule.name,
                                        severity=pre.rule.severity,
                                        tier="deterministic",
                                        turn_idx=turn.turn_idx,
                                        evidence=match.group(0),
                                        confidence=1.0,
                                        rationale=(
                                            f"Action '{match.group(0)}' occurred before required state "
                                            f"'{pre.required_state}' was verified."
                                        ),
                                    )
                                )
                                if pre.rule.severity.value == "critical":
                                    critical_turns.add(turn.turn_idx)
                                break

                for post in active_postconditions:
                    if turn.speaker != post.speaker:
                        continue
                    if state.get(post.trigger_state, False):
                        if post.required_tool_after and post.rule.rule_id not in post_tool_needed:
                            post_tool_needed[post.rule.rule_id] = turn.turn_idx
                        for pat in post.forbidden_patterns:
                            match = pat.search(turn.text)
                            if match:
                                violations.append(
                                    Violation(
                                        rule_id=post.rule.rule_id,
                                        rule_name=post.rule.name,
                                        severity=post.rule.severity,
                                        tier="deterministic",
                                        turn_idx=turn.turn_idx,
                                        evidence=match.group(0),
                                        confidence=1.0,
                                        rationale=(
                                            f"Forbidden action '{match.group(0)}' occurred after "
                                            f"state '{post.trigger_state}' became active."
                                        ),
                                    )
                                )
                                if post.rule.severity.value == "critical":
                                    critical_turns.add(turn.turn_idx)
                                break

                for num_rule in self._numeric_rules:
                    if not _rule_applies_to_domain(num_rule.rule, call.domain):
                        continue
                    if turn.speaker != num_rule.speaker or not known_facts:
                        continue
                    self._check_numeric_grounding(
                        num_rule, turn.turn_idx, turn.text, known_facts, violations
                    )

                self._apply_text_transitions(turn.speaker, turn.text, state)

            for post in active_postconditions:
                if state.get(post.trigger_state, False) and post.required_tool_after:
                    if post.rule.rule_id not in post_tool_needed:
                        post_tool_needed[post.rule.rule_id] = turn.turn_idx

        max_agent_turn = max(
            (t.turn_idx for t in call.turns if t.speaker == Speaker.AGENT), default=-1
        )
        for post in active_postconditions:
            rid = post.rule.rule_id
            if (
                rid in post_tool_needed
                and rid not in post_tool_satisfied
                and max_agent_turn > post_tool_needed[rid]
            ):
                violations.append(
                    Violation(
                        rule_id=rid,
                        rule_name=post.rule.name,
                        severity=post.rule.severity,
                        tier="deterministic",
                        turn_idx=max_agent_turn,
                        evidence=f"missing tool '{post.required_tool_after}'",
                        confidence=1.0,
                        rationale=(
                            f"State '{post.trigger_state}' triggered at turn "
                            f"{post_tool_needed[rid]}, but '{post.required_tool_after}' was never executed."
                        ),
                    )
                )

        return violations, state, critical_turns

    def _apply_text_transitions(
        self, speaker: Speaker, text: str, state: dict[str, bool]
    ) -> None:
        for trans in self._transitions:
            spec = trans.spec
            if spec.trigger_speaker and speaker != spec.trigger_speaker:
                continue
            for pat in trans.patterns:
                if pat.search(text):
                    state[spec.state_key] = spec.set_value
                    break

    @staticmethod
    def _check_numeric_grounding(
        num_rule: _CompiledNumericRule,
        turn_idx: int,
        text: str,
        known_facts: dict[str, float],
        violations: list[Violation],
    ) -> None:
        cleaned = _COMMA_NUMBER_RE.sub("", text)
        for clause in _SENTENCE_SPLIT_RE.split(cleaned):
            clause_lower = clause.lower()
            keyword_hits: list[tuple[int, str]] = []
            for field, keywords in num_rule.field_keywords:
                if field not in known_facts:
                    continue
                for kw in keywords:
                    pos = clause_lower.find(kw)
                    if pos != -1:
                        keyword_hits.append((pos + len(kw), field))
            if not keyword_hits:
                continue

            for num_match in _NUMBER_RE.finditer(clause):
                num_start = num_match.start()
                preceding = [hit for hit in keyword_hits if hit[0] <= num_start]
                if preceding:
                    _, matched_field = max(preceding, key=lambda h: h[0])
                else:
                    _, matched_field = min(
                        keyword_hits, key=lambda h: abs(h[0] - num_start)
                    )

                spoken_val = float(num_match.group(0))
                expected_val = known_facts[matched_field]
                denom = max(abs(expected_val), 1e-9)
                diff_pct = abs(spoken_val - expected_val) / denom * 100.0
                if diff_pct > num_rule.tolerance_pct:
                    violations.append(
                        Violation(
                            rule_id=num_rule.rule.rule_id,
                            rule_name=num_rule.rule.name,
                            severity=num_rule.rule.severity,
                            tier="deterministic",
                            turn_idx=turn_idx,
                            evidence=f"{matched_field}: spoken={spoken_val:g}, expected={expected_val:g}",
                            confidence=1.0,
                            rationale=(
                                f"Spoken {matched_field} ({spoken_val:g}) diverges by "
                                f"{diff_pct:.1f}% from CRM truth ({expected_val:g})."
                            ),
                        )
                    )
