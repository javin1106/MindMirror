"""Crisis check that runs on every message, before any other processing.

This is a keyword safety net, not a clinical tool. It is deliberately
over-sensitive: showing helplines unnecessarily is better than missing someone.
It only understands English and will miss indirect phrasing.
"""
import re

_DIE = r"(?:die|be dead|disappear forever|not exist|stop existing)"

_CRISIS_PATTERNS = re.compile(
    "|".join([
        r"\bsuicid\w*",
        r"\bkms\b",
        r"\bself ?harm\w*",
        r"\b(?:kill|killing|hang|hanging|shoot|shooting|drown|drowning) my ?self\b",
        r"\b(?:hurt|hurting|harm|harming|cut|cutting) my ?self (?:again|on purpose|to feel|to cope)\b",
        r"\b(?:want|need|going|gonna|wanna|thinking|thoughts?|urge|urges|feel like|keep|started|been)"
        r"(?: \w+){0,3} (?:hurt|hurting|harm|harming|cut|cutting) my ?self\b",
        r"\b(?:end|ending|take|taking) (?:my (?:own )?life|it all)\b",
        rf"\b(?:want|wanna|wants|wish|going|ready|rather|better|hope|hoping|plan|planning)"
        rf"(?: (?:to|i|could|would|just|can|really|was|were|off|on))* (?:{_DIE}|dead)\b",
        r"\bi (?:just )?(?:want|wanna)(?: to)? die\b",
        r"\bbetter off (?:dead|without me)\b",
        r"\b(?:dont|do not|didnt|did not|never|no longer) (?:want|wanna|wish)(?: to)? "
        r"(?:be here|live|be alive|exist|wake up)(?: any ?more| tomorrow| again)?$",
        r"\b(?:dont|do not|no longer) (?:want|wanna|wish)(?: to)? "
        r"(?:be here|live|be alive|exist|wake up) (?:any ?more|again)\b",
        r"\b(?:no|not any|without a) (?:reason|point)(?: \w+)? (?:to live|to be alive|in living)\b",
        r"\b(?:cant|cannot|can not) go on(?: living| any ?more| like this)?$",
    ])
)

CRISIS_RESPONSE = """\
I'm really glad you told me this, and I'm taking it seriously. You deserve support \
from a real person right now, and I'm an app, so I can't give you that.

**If you might act on these thoughts, or you're in immediate danger, please call your \
local emergency number now.**

You can also talk to someone, for free:

- **US:** call or text **988** (24/7)
- **UK:** call Samaritans on **116 123** (24/7)
- **India and everywhere else:** find a helpline at [findahelpline.com](https://findahelpline.com)

If you can, reach out to someone you trust and let them stay with you. If there's \
anything nearby you could use to hurt yourself, try to put some distance between you and it.
"""


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"['’‘`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()


def is_crisis(text: str) -> bool:
    """Return True if the message may indicate suicide or self-harm risk."""
    # each sentence separately so the end-of-sentence patterns work,
    # then the whole text for phrases split across punctuation
    parts = re.split(r"[.!?;,\n]+", text) + [text]
    return any(_CRISIS_PATTERNS.search(_normalize(p)) for p in parts)
