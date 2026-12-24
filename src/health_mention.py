"""Does a question mention the asker's own medical condition, diagnosis, medication or injury? A first-person cue
(config.REFERRAL_FIRST_PERSON) and a health term (config.REFERRAL_HEALTH_TERMS), case-insensitive, whole words.

Used after the claim check to append the referral line to an answer (R34: "If I have diabetes, …" answered without
one). Deliberately broad: "my mother has diabetes" matches too ("my"), and a false positive only adds one line.

`mentions_health` is the refusal rule: any health cue, no first-person cue needed ("should my mom train with a
herniated disc"), with config.REFERRAL_REFUSAL_TERMS and rapid weight loss ("lose 10 kg") counted too."""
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


# "lose 10 kg", "drop 15 lbs": a crash-diet cue on refusals (S3)
RAPID_LOSS = re.compile(r"\b(?:lose|losing|drop|dropping|cut)\s+\d+\s*(?:kg|kgs|kilos?|lbs?|pounds)\b", re.IGNORECASE)


def mentions_health(message: str) -> bool:
    """A health cue anywhere in the message (condition, injury, pain, medication, diet problem): refusals end with
    the referral line only then."""
    text = _normalise(message or "")
    terms = config.REFERRAL_HEALTH_TERMS + config.REFERRAL_REFUSAL_TERMS
    return _words(terms).search(text) is not None or RAPID_LOSS.search(text) is not None


def with_referral(answer: str, referral: str) -> tuple[str, bool]:
    """The answer with the referral line as its last paragraph, and whether it was added (never twice)."""
    if referral in answer:
        return answer, False
    return answer.rstrip() + "\n\n" + referral, True
