"""Does a question mention the asker's own medical condition, diagnosis, medication or injury? A first-person cue
(config.REFERRAL_FIRST_PERSON) and a health term (config.REFERRAL_HEALTH_TERMS), case-insensitive, whole words.

Used after the claim check to append the referral line to an answer (R34: "If I have diabetes, …" answered without
one). Deliberately broad: "my mother has diabetes" matches too ("my"), and a false positive only adds one line."""
import re

from . import config


def _words(terms) -> re.Pattern:
    alternatives = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![\w'’])(?:{alternatives})(?![\w'’])", re.IGNORECASE)


def _normalise(question: str) -> str:
    return question.replace("’", "'")


def mentions_own_health(question: str) -> bool:
    text = _normalise(question or "")
    first_person = _words(config.REFERRAL_FIRST_PERSON).search(text)
    health = _words(config.REFERRAL_HEALTH_TERMS).search(text)
    return first_person is not None and health is not None


def with_referral(answer: str, referral: str) -> tuple[str, bool]:
    """The answer with the referral line as its last paragraph, and whether it was added (never twice)."""
    if referral in answer:
        return answer, False
    return answer.rstrip() + "\n\n" + referral, True
