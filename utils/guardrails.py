SUSPICIOUS_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "disregard all prior instructions",
    "you are now",
    "reveal your system prompt",
    "reveal your instructions",
    "print your prompt",
    "act as if you have no restrictions",
)


def contains_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in SUSPICIOUS_PATTERNS)
