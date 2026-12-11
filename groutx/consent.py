"""Work unit 1.0: consent notice displayed before any scoring.

The agent must not analyse a call until the user confirms consent.
If the user does not confirm, all scores are suppressed (NO_SCORE).

Consent text: "This agent analyses voice patterns. No personal data is stored or transmitted."
User must reply CONFIRMED or SCORE is suppressed.
"""

CONSENT_TEXT = "This agent analyses voice patterns. No personal data is stored or transmitted."

RESPONSE_CONFIRMED = "CONFIRMED"
RESPONSE_SCORE_SUPPRESSED = "NO_SCORE"


def check_consent(user_response: str) -> bool:
    """Return True if user confirmed, False if score should be suppressed.

    The caller must display CONSENT_TEXT to the user before calling this.
    Only the exact string CONFIRMED (case‑insensitive) grants consent.
    Any other response, including empty string, means NO_SCORE.
    """
    if user_response.strip().upper() == RESPONSE_CONFIRMED:
        return True
    return False


def suppress_score_if_needed(user_response: str) -> tuple[bool, bool]:
    """Check consent and return (proceed, score_suppressed).

    proceed: True if user confirmed consent, may continue scoring.
    score_suppressed: True if user did not confirm; caller must set all scores to NaN/None.
    """
    proceeded = check_consent(user_response)
    score_suppressed = not proceeded
    return proceeded, score_suppressed