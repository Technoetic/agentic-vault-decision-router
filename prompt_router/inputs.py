"""Build the smallest external input for a submission."""

import re
from dataclasses import dataclass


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
PRIVATE = re.compile(
    r"-----BEGIN|(?:sk|gh[pousr]|github_pat|AIza|AKIA|ASIA)[_-]?[a-zA-Z0-9_-]{12,}"
    r"|[A-Za-z0-9_+/=-]{30,}|https?://\S*[?@]|[\w.+-]+@[\w.-]+\.\w+"
    r"|(?:\+?\d[\d(). -]{6,}\d)|(?:api[_ -]?key|access[_ -]?token|authorization|password|secret|bearer|비밀번호|주민등록|연락처|주소)\s*[:=： ]"
    r"|(?:[A-Za-z]:\\|/(?:home|Users|etc)/)|(?:[가-힣]+(?:특별시|광역시|자치도|로|길)\s*\d)"
    r"|\d+\s+[A-Za-z ]+\s(?:Street|Road|Avenue|Boulevard)\b",
    re.I,
)


@dataclass(frozen=True)
class Input:
    command: str
    state: str
    signals: frozenset
    selected: bool
    short: bool


def prepare(prompt, *, allow_excerpt=False):
    limited = prompt[:32768]
    parts = EXCERPT.findall(limited)
    # Keep in-band route controls outside excerpts. Private input only contributes
    # descriptors from the finite vocabulary; no substring from it is emitted.
    command = EXCERPT.sub(" ", limited).casefold()
    signals = frozenset(label for label, pattern in SIGNALS.items() if re.search(pattern, command, re.I))
    if (allow_excerpt and len(parts) == 1 and 0 < len(parts[0].strip()) <= 1600
            and not PRIVATE.search(parts[0]) and "<route-input" not in parts[0].lower()
            and not any(ord(c) < 32 and c not in "\t\r\n" for c in parts[0])):
        return Input(command, parts[0].strip(), signals, True, len(parts[0].strip()) <= 1600)
    state = "Local intent descriptors: " + (", ".join(sorted(signals)) or "unspecified user request")
    return Input(command, state, signals, False, len(prompt) <= 1600)
