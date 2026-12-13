"""Build the smallest external input for a submission with Unicode hardening and 3-tier sanitization."""

from dataclasses import dataclass
import re
import unicodedata


# These public descriptors may leave the machine. Matching text itself stays local.
SIGNALS = {
    "find tools or information": r"찾|조회|검색|도구|스킬|\b(find|look up|lookup|search|tools?|skills?|mcp)\b",
    "compare or rank candidates": r"후보|재정렬|리랭|비교|\b(rerank|rank|candidates?|compare)\b",
    "calendar or meetings": r"회의|캘린더|일정|\b(meetings?|schedule|calendar)\b",
    "tomorrow": r"내일|\btomorrow\b",
    "morning": r"오전|아침|\bmorning\b",
    "orders or stock": r"발주|주문|재고|\b(orders?|stock|inventory)\b",
    "shipping or delivery": r"배송|납기|납품|\b(delivery|shipping|shipment)\b",
    "billing or payment": r"청구|결제|환불|\b(billing|payment|refund)\b",
    "vault notes or inbox": r"인박스|메모|노트|옵시디언|볼트|\b(vault|inbox|notes?|obsidian)\b",
    "source or evidence": r"출처|근거|\b(evidence|sources?|citations?)\b",
    "draft or rewrite": r"작성|공지|초안|편집|다듬|써\s*줘|번역|\b(write|draft|rewrite|edit|translate)\b",
    "code or tests": r"코드|구현|버그|테스트|함수|\b(code|coding|implement|bug|tests?|function|refactor)\b",
    "explain or summarize": r"설명|요약|차이|\b(explain|summari[sz]e|difference)\b",
    "classification or tagging": r"분류|태깅|태그|\b(classify|classification|tags?|tagging)\b",
    "binary judgment": r"예\s*[/·]\s*아니오|참\s*[/·]\s*거짓|\b(yes/no|true/false|noul)\b",
    "rubric score": r"명확도|채점|점수|\b(score|scoring|rubric|clarity)\b",
    "greeting or conversation": r"안녕|반가|\b(hello|hi|hey)\b",
}
EXCERPT = re.compile(r"<route-input>(.*?)</route-input>", re.S | re.I)

# Linear, non-overlapping English street address pattern (immune to ReDoS).
_EN_STREET = r"\d+[ \t]+[A-Za-z]+(?:[ \t]+[A-Za-z]+){0,6}[ \t]+(?:Street|Road|Avenue|Boulevard)\b"

# High-risk secrets and regulated identifiers are always hard-blocked, never redacted-and-sent.
SECRET_HARD_BLOCK = re.compile(
    r"-----BEGIN|(?:sk|gh[pousr]|github_pat|AIza|AKIA|ASIA)[_-]?[a-zA-Z0-9_-]{12,}"
    r"|[A-Za-z0-9_+/=-]{30,}"
    r"|(?:api[_ -]?key|access[_ -]?token|authorization|password|secret|bearer|비밀번호|주민등록)\s*[:=： ]"
    r"|(?<!\d)\d{6}[-\s]{0,3}[1-8]\d{6}(?!\d)",
    re.I,
)

# Combined private-content detector used by default fail-closed mode and post-redaction checks.
PRIVATE = re.compile(
    r"-----BEGIN|(?:sk|gh[pousr]|github_pat|AIza|AKIA|ASIA)[_-]?[a-zA-Z0-9_-]{12,}"
    r"|[A-Za-z0-9_+/=-]{30,}|https?://\S*[?@]|[\w.+-]+@[\w.-]+\.\w+"
    r"|(?:\+?\d[\d(). -]{6,}\d)|(?:api[_ -]?key|access[_ -]?token|authorization|password|secret|bearer|비밀번호|주민등록|연락처|주소)\s*[:=： ]"
    r"|(?:[A-Za-z]:\\|/(?:home|Users|etc)/)|(?:[가-힣]+(?:특별시|광역시|자치도|로|길)\s*\d)"
    r"|" + _EN_STREET,
    re.I,
)

# Redactable contextual PII patterns for opt-in Minim 3-tier sanitization (keep / abstract / prune).
_PII_REDACTORS = (
    (re.compile(r"https?://\S*[?@]\S*", re.I), "<URL>"),
    (re.compile(r"[\w.+-]+@[\w.-]+\.\w+", re.I), "<EMAIL>"),
    (re.compile(r"(?:[A-Za-z]:\\[^\s\"'<>|]+|/(?:home|Users|etc)/[^\s\"'<>|]+)", re.I), "<PATH>"),
    (re.compile(r"(?:연락처|주소)\s*[:=： ][^\n,;]+", re.I), "<CONTACT>"),
    (re.compile(r"(?:[가-힣]+(?:특별시|광역시|자치도|로|길)\s*\d[^\n,;]*)", re.I), "<ADDRESS>"),
    (re.compile(_EN_STREET + r"[^\n,;]*", re.I), "<ADDRESS>"),
    (re.compile(r"\+?\d[\d(). -]{6,}\d"), "<PHONE>"),
)

_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d(?:[ \t./-]|\r?\n)?){13,19}(?!\d)")
_EN_NEG_PREFIX = re.compile(
    r"(?:^|[\s,;.(])(?:don['’]?t|do\s+not|never|no|not\s+to|without|skip|avoid)\s+"
    r"(?:(?!(?:and|but|just|instead|then|rather)\b)\w+\s+){0,2}$",
    re.I,
)
_KO_NEG_SUFFIX = re.compile(r"^[가-힣\s]{0,6}(?:하지\s*말|하지\s*마|짜지\s*말|짜지\s*마|말고|않고|없이|제외|빼고|안\s*해도|안\s*할)")
_DELIM_SPOOF = re.compile(r"</?\s*route-input\b", re.I)
_DELIM_TAG = re.compile(r"</?\s*route-input\s*>", re.I)

_HANGUL_FILLERS = frozenset((0x115F, 0x1160, 0x3164, 0xFFA0))
_STEALTH_SINGLES = frozenset((0x00AD, 0x034F, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF))
_MAX_RAW_EXCERPT = 4096


def _is_stealth_or_control(ch: str) -> bool:
    cp = ord(ch)
    if ch in "\t\r\n":
        return False
    cat = unicodedata.category(ch)
    if cat in ("Cf", "Cc"):
        return True
    if (0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF
            or 0x180B <= cp <= 0x180E
            or 0xE0000 <= cp <= 0xE007F
            or 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069
            or cp in _STEALTH_SINGLES or cp in _HANGUL_FILLERS):
        return True
    return False


def has_stealth_unicode(text: str) -> bool:
    """Detect Cf/Cc controls (incl. DEL/C1), BiDi overrides, Variation Selectors, CGJ, Hangul fillers, and Tag chars."""
    return any(_is_stealth_or_control(ch) for ch in text)


def normalize_for_scan(text: str) -> str:
    """NFKC-normalize and strip invisible format/control/VS/CGJ/filler/tag characters before security scanning."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if not _is_stealth_or_control(ch))


def script_class(text: str) -> str:
    """Coarse writing-system class of a prompt: "hangul", "latin", "mixed" or "other".

    Recorded only in opt-in local telemetry so escalation rates can be compared
    across language groups. Hossen et al. (arXiv:2610.23249) report that routing
    on one global confidence threshold escalates some languages far more often
    than others. No text, token or count leaves this function.
    """
    hangul = latin = 0
    for ch in _DELIM_TAG.sub(" ", text[:8192]):
        cp = ord(ch)
        if 0xAC00 <= cp <= 0xD7A3 or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            hangul += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if not hangul and not latin:
        return "other"
    # Hangul syllables carry roughly a word part each; weigh them against Latin letters.
    weighted = hangul * 2
    if hangul and latin and min(weighted, latin) * 4 >= max(weighted, latin):
        return "mixed"
    return "hangul" if weighted >= latin else "latin"


def _has_luhn_card(text: str) -> bool:
    for match in _CARD_CANDIDATE.finditer(text):
        digits = [int(c) for c in match.group(0) if c.isdigit()]
        if not 13 <= len(digits) <= 19:
            continue
        total = 0
        parity = len(digits) % 2
        for idx, digit in enumerate(digits):
            if idx % 2 == parity:
                digit *= 2
                if digit > 9:
                    digit -= 9
            total += digit
        if total % 10 == 0:
            return True
    return False


def contains_private(text: str) -> bool:
    """True when text contains stealth/control Unicode, secrets, RRN, Luhn cards, or PII."""
    if has_stealth_unicode(text):
        return True
    normalized = normalize_for_scan(text)
    return bool(SECRET_HARD_BLOCK.search(normalized) or PRIVATE.search(normalized) or _has_luhn_card(normalized))


def _is_negated(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 28):start]
    if _EN_NEG_PREFIX.search(before):
        return True
    after = text[end:min(len(text), end + 20)]
    if _KO_NEG_SUFFIX.search(after):
        return True
    return False


def requested(command: str, pattern: str) -> bool:
    """Apply the same negation check to intent descriptors and routing controls."""
    return any(not _is_negated(command, match.start(), match.end())
               for match in re.finditer(pattern, command, re.I))


def _match_signals(command: str) -> frozenset:
    return frozenset(label for label, pattern in SIGNALS.items() if requested(command, pattern))


def sanitize_excerpt_text(text: str) -> tuple[str | None, bool]:
    """Minim 3-tier sanitization: hard-block secrets/stealth Unicode, abstract PII spans, verify clean."""
    if len(text) > _MAX_RAW_EXCERPT or has_stealth_unicode(text):
        return None, False
    normalized = normalize_for_scan(text).strip()
    if not 0 < len(normalized) <= 1600 or _DELIM_SPOOF.search(normalized):
        return None, False
    if SECRET_HARD_BLOCK.search(normalized) or _has_luhn_card(normalized):
        return None, False
    redacted = normalized
    changed = False
    for pattern, placeholder in _PII_REDACTORS:
        updated = pattern.sub(placeholder, redacted)
        if updated != redacted:
            changed = True
            redacted = updated
    if (not 0 < len(redacted) <= 1600 or SECRET_HARD_BLOCK.search(redacted)
            or PRIVATE.search(redacted) or _has_luhn_card(redacted)):
        return None, False
    return redacted, changed


@dataclass(frozen=True)
class Input:
    command: str
    state: str
    signals: frozenset
    selected: bool
    short: bool
    sanitized: bool = False


def prepare(prompt, *, allow_excerpt=False, sanitize_excerpt=False):
    limited = prompt[:32768]
    parts = EXCERPT.findall(limited)
    # Keep in-band route controls outside excerpts. Private input only contributes
    # descriptors from the finite vocabulary; no substring from it is emitted.
    command = normalize_for_scan(EXCERPT.sub(" ", limited)).casefold()
    signals = _match_signals(command)
    if allow_excerpt and len(parts) == 1:
        raw_part = parts[0]
        if len(raw_part) <= _MAX_RAW_EXCERPT and not has_stealth_unicode(raw_part):
            norm_part = normalize_for_scan(raw_part)
            stripped = raw_part.strip()
            if (0 < len(stripped) <= 1600
                    and not _DELIM_SPOOF.search(norm_part)
                    and not contains_private(stripped)):
                return Input(command, stripped, signals, True, len(stripped) <= 1600, False)
            if sanitize_excerpt:
                redacted, was_sanitized = sanitize_excerpt_text(raw_part)
                if redacted is not None:
                    return Input(command, redacted, signals, True, len(redacted) <= 1600, was_sanitized)
    state = "Local intent descriptors: " + (", ".join(sorted(signals)) or "unspecified user request")
    return Input(command, state, signals, False, len(prompt) <= 1600, False)
