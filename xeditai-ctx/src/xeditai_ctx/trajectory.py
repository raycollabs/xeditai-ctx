import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

STAGES = ('design', 'coding', 'testing', 'deployment')

_STAGE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    'design': (
        re.compile(r'\b(?:design|architecture|schema|migration|plan|rfc|spec|contract|diagram|ontology)\b', re.IGNORECASE),
    ),
    'coding': (
        re.compile(r'\b(?:implement|refactor|write|edit|patch|function|class|endpoint|module|fix)\b', re.IGNORECASE),
        re.compile(r'\.(?:py|ts|tsx|js|go|rs|sql)\b', re.IGNORECASE),
    ),
    'testing': (
        re.compile(r'\b(?:test|pytest|unittest|mypy|ruff|assert|coverage|reproduce|fail(?:ed|ing)?|traceback)\b', re.IGNORECASE),
    ),
    'deployment': (
        re.compile(r'\b(?:deploy|release|docker|kubernetes|helm|terraform|ci|cd|rollback|tag|pypi|publish)\b', re.IGNORECASE),
    ),
}

_NEXT_STAGE: dict[str, str] = {
    'design': 'coding',
    'coding': 'testing',
    'testing': 'deployment',
    'deployment': 'deployment',
}

_TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    'auth': re.compile(r'\b(?:auth|jwt|oauth|pkce|token|session|rbac|rls|permission)\b', re.IGNORECASE),
    'database': re.compile(r'\b(?:sql|postgres|sqlite|pgvector|migration|schema|index|query)\b', re.IGNORECASE),
    'caching': re.compile(r'\b(?:cache|kv|prefix|redis|ttl|memo)\b', re.IGNORECASE),
    'concurrency': re.compile(r'\b(?:lease|lock|worker|async|thread|race|retry|idempoten\w*)\b', re.IGNORECASE),
    'testing': re.compile(r'\b(?:pytest|unittest|mock|fixture|benchmark|eval)\b', re.IGNORECASE),
    'deployment': re.compile(r'\b(?:docker|helm|ci|pypi|release|tag|monitor)\b', re.IGNORECASE),
}


@dataclass(frozen=True)
class StagePrediction:
    current_stage: str
    predicted_next_stage: str
    confidence: float
    topics: tuple[str, ...]
    signals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        # Sample: Convert StagePrediction for coding -> testing into a JSON-ready dict.
        return {
            'current_stage': self.current_stage,
            'predicted_next_stage': self.predicted_next_stage,
            'confidence': self.confidence,
            'topics': list(self.topics),
            'signals': list(self.signals),
        }


class StagePredictor:
    def __init__(
        self,
        classifier_fn: Callable[[Sequence[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        # Sample: Create StagePredictor with deterministic heuristics and optional model callback.
        self.classifier_fn = classifier_fn

    def predict(
        self,
        turns: Sequence[dict[str, Any]],
        *,
        prior_stage: str | None = None,
    ) -> StagePrediction:
        # Sample: Pass 2 turns mentioning pytest FAIL. Return current_stage "testing" and next "deployment".
        if self.classifier_fn is not None:
            raw = self.classifier_fn(turns)
            current = str(raw.get('current_stage', prior_stage or 'coding'))
            if current not in STAGES:
                current = prior_stage if prior_stage in STAGES else 'coding'
            nxt = str(raw.get('predicted_next_stage', _NEXT_STAGE[current]))
            if nxt not in STAGES:
                nxt = _NEXT_STAGE[current]
            return StagePrediction(
                current_stage=current,
                predicted_next_stage=nxt,
                confidence=float(raw.get('confidence', 0.8)),
                topics=tuple(str(t) for t in raw.get('topics', ())),
                signals=tuple(str(s) for s in raw.get('signals', ())),
            )

        tail = list(turns[-6:])
        combined = '\n'.join(str(t.get('text', '')) for t in tail)
        scores: dict[str, float] = {stage: 0.0 for stage in STAGES}
        signals: list[str] = []
        for idx, turn in enumerate(tail, 1):
            weight = 0.5 + (0.5 * idx / max(1, len(tail)))
            text = str(turn.get('text', ''))
            for stage, patterns in _STAGE_PATTERNS.items():
                for pattern in patterns:
                    matches = pattern.findall(text)
                    if matches:
                        scores[stage] += weight * len(matches)
                        signals.append(f'{stage}:{matches[0].lower()}')

        if prior_stage in STAGES:
            scores[prior_stage] += 0.25

        best_stage = max(STAGES, key=lambda stage: (scores[stage], -STAGES.index(stage)))
        total = sum(scores.values())
        if total <= 0.0:
            best_stage = prior_stage if prior_stage in STAGES else 'design'
            confidence = 0.5
        else:
            confidence = round(min(0.99, max(0.5, scores[best_stage] / total)), 3)

        if best_stage == 'testing' and re.search(r'\b(?:fail\w*|error\w*|traceback|assert\w*)\b', combined, re.IGNORECASE):
            next_stage = 'coding'
        else:
            next_stage = _NEXT_STAGE[best_stage]

        topics = tuple(
            topic for topic, pat in _TOPIC_PATTERNS.items() if pat.search(combined)
        )
        deduped_signals = tuple(dict.fromkeys(signals))[:8]
        return StagePrediction(
            current_stage=best_stage,
            predicted_next_stage=next_stage,
            confidence=confidence,
            topics=topics,
            signals=deduped_signals,
        )
