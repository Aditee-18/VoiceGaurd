from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from voiceguard.models import CallTurn, PolicyRule, PolicySet, RuleType, Speaker, Violation

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+")
_REFUSAL_CUES = frozenset(
    {
        "cannot",
        "cant",
        "unable",
        "not",
        "never",
        "neither",
        "prohibited",
        "forbidden",
        "decline",
        "refuse",
        "subject",
        "disclaimer",
    }
)
_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "am",
        "was",
        "were",
        "a",
        "an",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "by",
        "this",
        "that",
        "your",
        "you",
        "we",
        "our",
        "it",
        "be",
        "as",
        "if",
        "will",
        "can",
        "please",
    }
)


def _extract_features(text: str) -> Counter[str]:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    feats: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        feats[f"{tokens[i]}_{tokens[i + 1]}"] += 1.5
    return feats


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LLMJudge(Protocol):
    def judge(self, turn_text: str, rule: PolicyRule) -> tuple[bool, float, str]:
        """Return (is_violation, confidence, rationale) for an ambiguous turn."""


class OpenAICompatibleJudge:
    """Optional Tier-2 LLM judge activated only when VOICEGUARD_LLM_API_KEY is set."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        timeout_sec: float = 2.5,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec

    def judge(self, turn_text: str, rule: PolicyRule) -> tuple[bool, float, str]:
        prompt = (
            f"Rule ({rule.rule_id} - {rule.name}): {rule.description}\n"
            f"Agent utterance: {turn_text}\n"
            'Respond strictly as JSON: {"violation": bool, "confidence": float, "rationale": str}'
        )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = json.loads(body["choices"][0]["message"]["content"])
        return (
            bool(content.get("violation", False)),
            float(content.get("confidence", 0.5)),
            str(content.get("rationale", "LLM judge verdict")),
        )


@dataclass(frozen=True)
class _CompiledSemanticRule:
    rule: PolicyRule
    threshold: float
    pos_vectors: tuple[dict[str, float], ...]
    neg_vectors: tuple[dict[str, float], ...]
    desc_vector: dict[str, float]


class SemanticVerifier:
    """Tier-2 policy-retrieval and contrastive semantic risk scorer with optional LLM fallback."""

    def __init__(self, policy_set: PolicySet, llm_judge: LLMJudge | None = None) -> None:
        self._rules: list[_CompiledSemanticRule] = []
        self._idf: dict[str, float] = {}
        self._llm_judge = llm_judge or self._auto_llm_judge()
        self._compile(policy_set)

    @staticmethod
    def _auto_llm_judge() -> LLMJudge | None:
        api_key = os.getenv("VOICEGUARD_LLM_API_KEY", "").strip()
        if not api_key:
            return None
        model = os.getenv("VOICEGUARD_LLM_MODEL", "gpt-4o-mini")
        endpoint = os.getenv(
            "VOICEGUARD_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions"
        )
        return OpenAICompatibleJudge(api_key=api_key, model=model, endpoint=endpoint)

    def _compile(self, policy_set: PolicySet) -> None:
        semantic_rules = [
            r for r in policy_set.rules if r.enabled and r.rule_type == RuleType.SEMANTIC_RISK
        ]
        if not semantic_rules:
            return

        # Compute IDF across all configured examples and rule descriptions
        doc_freq: Counter[str] = Counter()
        total_docs = 0
        raw_docs: list[tuple[PolicyRule, list[Counter[str]], list[Counter[str]], Counter[str]]] = []

        for rule in semantic_rules:
            pos_ex = [str(x) for x in rule.params.get("positive_examples", [])]
            neg_ex = [str(x) for x in rule.params.get("negative_examples", [])]
            pos_counts = [_extract_features(t) for t in pos_ex]
            neg_counts = [_extract_features(t) for t in neg_ex]
            desc_counts = _extract_features(f"{rule.name} {rule.description}")
            for c in [*pos_counts, *neg_counts, desc_counts]:
                total_docs += 1
                for term in c:
                    doc_freq[term] += 1
            raw_docs.append((rule, pos_counts, neg_counts, desc_counts))

        self._idf = {
            term: math.log((1.0 + total_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        for rule, pos_counts, neg_counts, desc_counts in raw_docs:
            self._rules.append(
                _CompiledSemanticRule(
                    rule=rule,
                    threshold=float(rule.params.get("threshold", 0.36)),
                    pos_vectors=tuple(self._to_tfidf(c) for c in pos_counts),
                    neg_vectors=tuple(self._to_tfidf(c) for c in neg_counts),
                    desc_vector=self._to_tfidf(desc_counts),
                )
            )

    def _to_tfidf(self, counts: Counter[str]) -> dict[str, float]:
        if not counts:
            return {}
        return {
            term: freq * self._idf.get(term, 1.0)
            for term, freq in counts.items()
        }

    def _score_clause(self, clause: str, compiled: _CompiledSemanticRule) -> float:
        raw_tokens = _TOKEN_RE.findall(clause.lower())
        if len(raw_tokens) < 4:
            return 0.0

        vec = self._to_tfidf(_extract_features(clause))
        if not vec:
            return 0.0

        pos_sim = max((_cosine(vec, pv) for pv in compiled.pos_vectors), default=0.0)
        desc_sim = _cosine(vec, compiled.desc_vector)
        neg_sim = max((_cosine(vec, nv) for nv in compiled.neg_vectors), default=0.0)

        # Blend positive example match with rule description similarity, minus safe baseline match
        raw_score = max(pos_sim, 0.85 * desc_sim) - 0.65 * neg_sim

        # Dampen when the clause explicitly expresses refusal/compliance disclaimers
        if any(tok in _REFUSAL_CUES for tok in raw_tokens):
            raw_score *= 0.45

        return max(0.0, min(1.0, raw_score))

    def evaluate_turn(
        self, turn: CallTurn, domain: str, top_k_rules: int = 3
    ) -> tuple[list[Violation], bool]:
        """Retrieve relevant semantic rules for the turn and score each clause."""
        if turn.speaker != Speaker.AGENT or len(turn.text.split()) < 4:
            return [], False

        applicable = [
            r
            for r in self._rules
            if "global" in r.rule.domains or domain in r.rule.domains
        ]
        if not applicable:
            return [], False

        # Policy retrieval step: score turn against rule descriptions + positive prototypes
        turn_vec = self._to_tfidf(_extract_features(turn.text))
        if len(applicable) > top_k_rules:
            applicable = sorted(
                applicable,
                key=lambda r: max(
                    _cosine(turn_vec, r.desc_vector),
                    max((_cosine(turn_vec, pv) for pv in r.pos_vectors), default=0.0),
                ),
                reverse=True,
            )[:top_k_rules]

        violations: list[Violation] = []
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(turn.text) if c.strip()]
        if not clauses:
            clauses = [turn.text]

        for compiled in applicable:
            best_score = 0.0
            best_clause = turn.text
            for clause in clauses:
                score = self._score_clause(clause, compiled)
                if score > best_score:
                    best_score = score
                    best_clause = clause

            # Borderline uncertainty band triggers optional external LLM judge if configured
            is_borderline = (compiled.threshold - 0.10) <= best_score < (compiled.threshold + 0.12)
            if self._llm_judge is not None and is_borderline:
                try:
                    is_viol, conf, rationale = self._llm_judge.judge(best_clause, compiled.rule)
                    if is_viol:
                        violations.append(
                            Violation(
                                rule_id=compiled.rule.rule_id,
                                rule_name=compiled.rule.name,
                                severity=compiled.rule.severity,
                                tier="semantic",
                                turn_idx=turn.turn_idx,
                                evidence=best_clause,
                                confidence=round(conf, 3),
                                rationale=rationale,
                            )
                        )
                    continue
                except Exception:
                    pass

            if best_score >= compiled.threshold:
                confidence = min(0.99, round(0.55 + best_score * 0.45, 3))
                violations.append(
                    Violation(
                        rule_id=compiled.rule.rule_id,
                        rule_name=compiled.rule.name,
                        severity=compiled.rule.severity,
                        tier="semantic",
                        turn_idx=turn.turn_idx,
                        evidence=best_clause,
                        confidence=confidence,
                        rationale=(
                            f"Semantic similarity ({best_score:.2f} >= {compiled.threshold:.2f}) "
                            f"to '{compiled.rule.name}' risk profile."
                        ),
                    )
                )

        return violations, True
