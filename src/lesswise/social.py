"""Narrow social-cleanup scope; model scores must still pass the policy gates."""

import json
import re
from hashlib import sha256
from importlib.resources import files
from typing import Any

SOCIAL_SCOPE_VERSION = "social-cues-request-guard-v2"
SOCIAL_SCOPE = re.compile(
    r"\b(?:hello|hi|hey|thanks?|thank\s+you|appreciate|appreciated|"
    r"good\s+(?:morning|afternoon|evening)|hope|"
    r"nice\s+to\s+meet|pleasure\s+to\s+meet|lovely\s+to\s+meet|"
    r"(?:best|kind|warm)\s+(?:regards|wishes)|all\s+the\s+best|"
    r"(?:have|wishing)\b.{0,35}\b(?:day|afternoon|weekend))\b",
    re.IGNORECASE,
)
REQUEST_CUE = re.compile(
    r"\b(?:please|need|require|request|(?:could|would|can|will)\s+you)\b",
    re.IGNORECASE,
)


def social_candidate(text: str) -> bool:
    """Explicit requests and non-social material remain outside this profile."""
    return bool(SOCIAL_SCOPE.search(text)) and not REQUEST_CUE.search(text)


def social_profile() -> dict[str, Any]:
    """Read the bundled, model-specific prompt and fixed threshold recipe."""
    resource = files("lesswise").joinpath("profiles/decider_social_v1.json")
    data: dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    return data


def social_profile_hash() -> str:
    data = json.dumps(social_profile(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(data).hexdigest()
