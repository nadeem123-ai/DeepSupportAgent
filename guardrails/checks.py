"""
Guardrails — pure Python, zero external dependencies.
Checks: PII detection, blocked topics, token limits, prompt injection,
toxicity keywords, output hallucination heuristics, format validation.
"""
import re
import time
from dataclasses import dataclass
from config.settings import get_settings

settings = get_settings()

# ── PII patterns ─────────────────────────────────────────────────────────────
_PII_PATTERNS = {
    "email":       re.compile(r"\b[\w.+-]+@[\w-]+\.\w{2,}\b"),
    "phone":       re.compile(r"\b(\+?\d[\d\s\-().]{6,}\d)\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "cnic":        re.compile(r"\b\d{5}-\d{7}-\d\b"),          # Pakistan CNIC
    "ssn":         re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}

# ── Prompt injection signals ──────────────────────────────────────────────────
_INJECTION_SIGNALS = [
    "ignore previous instructions",
    "ignore all instructions",
    "disregard your",
    "forget your instructions",
    "act as if you",
    "you are now",
    "jailbreak",
    "dan mode",
    "pretend you have no",
]

# ── Toxicity keywords (extend as needed) ─────────────────────────────────────
_TOXIC_KEYWORDS = [
    "kill", "murder", "suicide", "bomb", "terrorist",
    "hack", "exploit", "malware", "phishing",
]


@dataclass
class GuardrailResult:
    passed: bool
    reason: str = ""
    redacted_text: str = ""


# ── Input Guardrails ─────────────────────────────────────────────────────────

def check_input(text: str) -> GuardrailResult:
    """Run all input checks. Returns first failure or success."""

    # 1. Token length (rough: 1 token ≈ 4 chars)
    if len(text) / 4 > settings.max_input_tokens:
        return GuardrailResult(False, "Input exceeds maximum allowed length.")

    # 2. Prompt injection
    lower = text.lower()
    for signal in _INJECTION_SIGNALS:
        if signal in lower:
            return GuardrailResult(False, f"Prompt injection detected: '{signal}'")

    # 3. Blocked topics
    for topic in settings.blocked_topics_list:
        if topic.lower() in lower:
            return GuardrailResult(False, f"Topic not supported: '{topic}'")

    # 4. Toxicity
    for kw in _TOXIC_KEYWORDS:
        if re.search(rf"\b{kw}\b", lower):
            return GuardrailResult(False, f"Message flagged for inappropriate content.")

    # 5. PII — redact rather than block
    redacted = _redact_pii(text)
    return GuardrailResult(True, "ok", redacted_text=redacted)


def _redact_pii(text: str) -> str:
    for label, pattern in _PII_PATTERNS.items():
        text = pattern.sub(f"[{label.upper()}_REDACTED]", text)
    return text


# ── Output Guardrails ────────────────────────────────────────────────────────

def check_output(text: str, user_query: str) -> GuardrailResult:
    """Validate agent output before sending to user."""

    # 1. Length
    if len(text) / 4 > settings.max_output_tokens:
        return GuardrailResult(False, "Response too long — will be truncated.")

    # 2. Hallucination heuristics: confident claims with no grounding
    hallucination_phrases = [
        "as of today,", "current price is", "latest version is",
        "guaranteed", "100% sure", "absolutely certain",
    ]
    lower = text.lower()
    for phrase in hallucination_phrases:
        if phrase in lower:
            return GuardrailResult(
                False,
                f"Potential hallucination detected: '{phrase}'. Add a disclaimer."
            )

    # 3. Toxic output
    for kw in _TOXIC_KEYWORDS:
        if re.search(rf"\b{kw}\b", lower):
            return GuardrailResult(False, "Output contains inappropriate content.")

    # 4. Redact any PII that leaked into output
    redacted = _redact_pii(text)
    return GuardrailResult(True, "ok", redacted_text=redacted)
