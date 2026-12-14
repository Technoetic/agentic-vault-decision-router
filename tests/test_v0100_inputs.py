"""v0.10.0 input checks.

- Token formats from gitleaks, keyword and URI-credential rules: selected text only.
- The Unicode Default_Ignorable_Code_Point set: every path (labels, catalog, prompts).
- Unassigned code points and nonspacing-mark runs (UTS #39 section 5.4): selected text only.
"""

import json
import os
from pathlib import Path
import tempfile
import time
import unicodedata
import unittest
from unittest.mock import patch

from decision_router import catalog, inputs, router


# Token-shaped strings are assembled at run time, so this file holds no literal
# that a secret scanner would report.
BODY20 = "AbCd-Ef_GhIjKlMnOpQr"
BODY22 = BODY20 + "St"
TOKENS = {
    "gitlab-cicd-job-token": "gl" + "cbt-1_" + BODY20,
    "gitlab-deploy-token": "gl" + "dt-" + BODY20,
    "gitlab-feature-flag-client-token": "gl" + "ffct-" + BODY20,
    "gitlab-feed-token": "gl" + "ft-" + BODY20,
    "gitlab-pat": "gl" + "pat-" + BODY20,
    "gitlab-rrt": "GR13" + "48941" + BODY20,
    "gitlab-runner-authentication-token": "gl" + "rt-" + BODY20,
    "gitlab-scim-token": "gl" + "soat-" + BODY20,
    "square-access-token": "EA" + "AA" + BODY22,
}
SQUARE_SANDBOX_STYLE = "sq0" + "atp-" + BODY22
KEYWORD_SECRETS = ("passwd: hunter2", "PWD=hunter2", "db_pwd=hunter2", "user.passwd = hunter2",
                   "비번: 1234", "비번\uff1a1234", "패스워드=abcd", "패스워드 : abcd")
URI_SECRETS = ("redis://admin:hunter2@cache", "postgres://u:p@db/x", "amqp://user:pass@rabbit",
               "redis://:hunter2@cache:6379/0", "jdbc:mysql://app:pw@db/app", "REDIS://A:B@C",
               "connect to mongodb+srv://ops:p4ss@cluster0 now")
BENIGN = ("Raise the token limit for this model", "Explain the OAuth login flow", "토큰 수를 줄여 줘",
          "인증 방식과 인증키 발급 절차를 비교해 줘", "암호화 방식을 설명해 줘", "creds 파일은 어디에 두나요?",
          "pwd 명령이 하는 일을 알려줘", "비번 바꾸는 법 알려줘", "패스워드 정책을 요약해 줘",
          "redis://cache:6379/0 연결이 끊겨요", "postgres://db/x", "amqp://rabbit", "s3://bucket/key",
          "ssh://git@host/repo", "ftp://files/pub")
UNASSIGNED = ("hello \ufdd0 world", "plane four \U00050000 char", "end \uffff")
MARK_RUNS = ("a\u0300\u0301\u0302\u0303\u0304", "double\u0301\u0301 accent", "precomposed \u00e1\u0301",
             "1\u20dd\u20dd", "a" + "\u0301" * 10, "a\u0301\u0323\u0301")
MARKS_OK = ("a\u0300\u0301\u0302\u0303 four marks", "Tiếng Việt có dấu", "ภาษาไทย ญี่ปุ่น", "हिन्दी भाषा",
            "한국어 문장입니다", "がぎぐげご", "1\u20dd circled")
# Default_Ignorable code points the v0.8.0 hand-written list did not cover.
NEWLY_COVERED = ([0x17B4, 0x17B5, 0x180F, 0x2065] + list(range(0xFFF0, 0xFFF9))
                 + list(range(0xE0080, 0xE0100)) + list(range(0xE01F0, 0xE1000)))

_V080_FILLERS = frozenset((0x115F, 0x1160, 0x3164, 0xFFA0))
_V080_SINGLES = frozenset((0x00AD, 0x034F, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF))


def _v080_is_stealth_or_control(ch):
    """Frozen copy of the v0.8.0 check, kept for comparison."""
    cp = ord(ch)
    if ch in "\t\r\n":
        return False
    if unicodedata.category(ch) in ("Cf", "Cc"):
        return True
    return (0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF or 0x180B <= cp <= 0x180E
            or 0xE0000 <= cp <= 0xE007F or 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069
            or cp in _V080_SINGLES or cp in _V080_FILLERS)


def _selected(text, sanitize):
    return inputs.prepare(f"classify <route-input>{text}</route-input>",
                          allow_excerpt=True, sanitize_excerpt=sanitize)


class SelectedTextTokenRuleTests(unittest.TestCase):
    def test_rule_table_names_the_gitleaks_rule_ids(self):
        self.assertEqual([rule_id for rule_id, _ in inputs._GITLEAKS_RULES], list(TOKENS))

    def test_each_token_format_blocks_selected_text_on_both_paths(self):
        for rule_id, token in list(TOKENS.items()) + [("square-access-token", SQUARE_SANDBOX_STYLE)]:
            for text in (token, f"rotate {token} today", f"key='{token}';"):
                with self.subTest(rule=rule_id, text=text):
                    self.assertTrue(inputs.contains_private(text, selected_text=True))
                    for sanitize in (False, True):
                        item = _selected(text, sanitize)
                        self.assertFalse(item.selected)
                        self.assertFalse(item.sanitized)
                        self.assertEqual(item.state, "Local intent descriptors: classification or tagging")

    def test_these_formats_passed_every_v080_check(self):
        for rule_id, token in list(TOKENS.items()) + [("square-access-token", SQUARE_SANDBOX_STYLE)]:
            with self.subTest(rule=rule_id):
                self.assertLess(len(token), 30)
                self.assertIsNone(inputs.SECRET_HARD_BLOCK.search(token))
                self.assertIsNone(inputs.PRIVATE.search(token))
                # Labels and catalog entries keep the v0.8.0 checks.
                self.assertFalse(inputs.contains_private(token))

    def test_lengths_alphabets_and_case_follow_gitleaks(self):
        for text in ("gl" + "pat-" + BODY20[:19], "gl" + "rt-" + BODY20[:19], "GR13" + "48941" + BODY20[:19],
                     "gl" + "cbt-_" + BODY20, "gl" + "dt-" + "AbCd.Ef GhIjKlMnOpQr",
                     "ea" + "aa" + BODY22, "EA" + "AA" + BODY22[:21], "x" + "EA" + "AA" + BODY22,
                     "Gl" + "pat-" + BODY20):
            with self.subTest(text=text):
                self.assertFalse(inputs._selected_secret(text))
        # A longer body still starts with a full token, as in gitleaks.
        self.assertTrue(inputs._selected_secret("gl" + "pat-" + BODY20 + "XYZ"))
        self.assertTrue(inputs._selected_secret("토큰" + "EA" + "AA" + BODY22 + "."))
        # The Square rule stops at 60 body characters; the 30-character rule takes over.
        long_square = "EA" + "AA" + "a" * 61
        self.assertIsNone(inputs._SELECTED_TOKENS.search(long_square))
        self.assertTrue(inputs.SECRET_HARD_BLOCK.search(long_square))

    def test_keywords_need_a_colon_or_equals_sign(self):
        for text in KEYWORD_SECRETS:
            with self.subTest(text=text):
                self.assertTrue(inputs.contains_private(text, selected_text=True))
                self.assertFalse(inputs.contains_private(text))
                for sanitize in (False, True):
                    self.assertFalse(_selected(text, sanitize).selected)
        for text in ("pwd 명령", "비번 바꾸는 법", "패스워드 정책", "mypwd=1", "cat /etc/passwd: no such file"):
            with self.subTest(text=text):
                self.assertFalse(inputs._selected_secret(inputs.normalize_for_scan(text)))

    def test_benign_sentences_stay_selectable(self):
        for text in BENIGN:
            for sanitize in (False, True):
                with self.subTest(text=text, sanitize=sanitize):
                    item = _selected(text, sanitize)
                    self.assertTrue(item.selected)
                    self.assertFalse(item.sanitized)
                    self.assertEqual(item.state, text)


class SelectedTextUriCredentialTests(unittest.TestCase):
    def test_credentials_in_non_http_uris_block_selected_text(self):
        for text in URI_SECRETS:
            with self.subTest(text=text):
                self.assertTrue(inputs.contains_private(text, selected_text=True))
                for sanitize in (False, True):
                    item = _selected(text, sanitize)
                    self.assertFalse(item.selected)
                    self.assertNotIn("@", item.state)

    def test_dotless_hosts_passed_every_v080_check(self):
        for text in URI_SECRETS:
            with self.subTest(text=text):
                self.assertFalse(inputs.contains_private(text))

    def test_http_urls_keep_the_v080_handling(self):
        url = "https://user:pw@example.com/x"
        self.assertFalse(inputs._selected_secret(url))
        self.assertFalse(_selected(url, False).selected)
        item = _selected(url, True)
        self.assertTrue(item.selected)
        self.assertTrue(item.sanitized)
        self.assertEqual(item.state, "<URL>")
        self.assertFalse(inputs._selected_secret("git+https://user:tok@github.com/a/b"))

    def test_dotted_non_http_hosts_are_now_blocked_instead_of_redacted(self):
        # v0.3.0 to v0.9.0 sent "postgres://admin:<EMAIL>/x" here: the e-mail redactor replaced
        # the password and host but left the user name (and the start of a password with $, ! or #).
        for text in ("postgres://admin:pw@db.example.com/x", "rtsp://admin:12345@192.168.1.10:554/s"):
            with self.subTest(text=text):
                self.assertTrue(inputs.contains_private(text))
                item = _selected(text, True)
                self.assertFalse(item.selected)
                self.assertNotIn("admin", item.state)

    def test_new_patterns_stay_fast_on_long_adversarial_text(self):
        # prepare() hands these patterns at most 1,600 characters before NFKC, which can
        # grow to 28,800 after it, so time each pattern directly on longer text.
        payloads = ("://" + "a" * 100_000, "x://a:" * 17_000, "://:" + "b" * 100_000, "gl" + "pat-" * 25_000,
                    "EA" + "AA" * 50_000, "pwd" * 34_000, "pwd" + " " * 100_000,
                    "\ube44\ubc88" + " " * 100_000, "://" + "a" * 256 + ":" + "b" * 100_000)
        patterns = {"tokens": inputs._SELECTED_TOKENS, "keywords": inputs._SELECTED_KEYWORDS,
                    "uri": inputs._URI_CREDENTIALS}
        for name, pattern in patterns.items():
            for payload in payloads:
                with self.subTest(pattern=name, payload=payload[:12]):
                    start = time.monotonic()
                    pattern.search(payload)
                    self.assertLess(time.monotonic() - start, 0.5)

    def test_long_selections_stay_fast_through_prepare(self):
        for payload in ("://" + "a" * 4000, "x://a:" * 650, "://:" + "b" * 3990, "gl" + "pat-" * 800,
                        "EA" + "AA" * 1990, "pwd" * 1300, "a" + "\u0301\u0302" * 1500, "\ufdd0" * 4000):
            with self.subTest(payload=payload[:12]):
                start = time.monotonic()
                inputs.prepare(f"<route-input>{payload}</route-input>", allow_excerpt=True, sanitize_excerpt=True)
                self.assertLess(time.monotonic() - start, 0.25)


class DefaultIgnorableTests(unittest.TestCase):
    def test_table_matches_the_unicode_18_property_size(self):
        table = inputs._DEFAULT_IGNORABLE
        self.assertEqual(len(table), 27)
        self.assertEqual(sum(high - low + 1 for low, high in table), 4174)
        for (_, high), (low, _) in zip(table, table[1:]):
            self.assertLess(high, low)

    def test_exactly_the_listed_code_points_are_newly_covered(self):
        new_check, old_check = inputs._is_stealth_or_control, _v080_is_stealth_or_control
        differing = [cp for cp in range(0x110000) if new_check(chr(cp)) != old_check(chr(cp))]
        self.assertEqual([cp for cp in differing if old_check(chr(cp))], [], "v0.8.0 caught these, v0.10.0 does not")
        # A later Unicode version may assign one of the reserved code points as a
        # format character, which v0.8.0 already caught.
        expected = {cp for cp in NEWLY_COVERED if unicodedata.category(chr(cp)) not in ("Cf", "Cc")}
        self.assertEqual(set(differing), expected)

    def test_braille_pattern_blank_is_not_default_ignorable(self):
        self.assertFalse(inputs.has_stealth_unicode("braille\u2800blank"))

    def test_newly_covered_characters_are_detected_and_stripped(self):
        for cp in (0x17B4, 0x17B5, 0x180F, 0x2065, 0xFFF0, 0xFFF8, 0xE0080, 0xE00FF, 0xE01F0, 0xE0FFF):
            text = f"sche{chr(cp)}dule"
            with self.subTest(cp=hex(cp)):
                self.assertTrue(inputs.has_stealth_unicode(text))
                self.assertTrue(inputs.contains_private(text))
                self.assertEqual(inputs.normalize_for_scan(text), "schedule")
                for sanitize in (False, True):
                    self.assertFalse(_selected(text, sanitize).selected)

    def test_prompt_is_normalized_before_marker_matching(self):
        item = inputs.prepare("내일 회\u180f의 sche\u17b4dule 정리")
        self.assertIn("calendar or meetings", item.signals)
        self.assertIn("tomorrow", item.signals)
        self.assertEqual(item.state, "Local intent descriptors: calendar or meetings, tomorrow")

    def test_label_or_catalog_text_with_a_newly_covered_character_is_invalid(self):
        with self.assertRaises(ValueError):
            router._labels({"labels": {"shipping": "Delivery\u17b4 status", "other": "Other"}})
        with self.assertRaises(ValueError):
            catalog.entries_with_examples({"catalog": [{"name": "a.b", "description": "List\u180f events"}]})
        with self.assertRaises(ValueError):
            catalog.entries_with_examples({"catalog": [{"name": "a.b", "description": "List events",
                                                        "examples": ["find\U000E0080 events"]}]})


class SelectedTextUnicodeTests(unittest.TestCase):
    def test_unassigned_code_points_block_only_selected_text(self):
        for text in UNASSIGNED:
            with self.subTest(text=ascii(text)):
                self.assertTrue(inputs._unusual_selected_unicode(text))
                self.assertTrue(inputs.contains_private(text, selected_text=True))
                self.assertFalse(inputs.contains_private(text))
                for sanitize in (False, True):
                    self.assertFalse(_selected(text, sanitize).selected)

    def test_nonspacing_mark_runs_block_only_selected_text(self):
        for text in MARK_RUNS:
            with self.subTest(text=ascii(text)):
                self.assertTrue(inputs._unusual_selected_unicode(text))
                self.assertFalse(inputs.contains_private(text))
                for sanitize in (False, True):
                    self.assertFalse(_selected(text, sanitize).selected)

    def test_ordinary_scripts_with_marks_stay_selectable(self):
        for text in MARKS_OK:
            with self.subTest(text=ascii(text)):
                self.assertFalse(inputs._unusual_selected_unicode(text))
                for sanitize in (False, True):
                    item = _selected(text, sanitize)
                    self.assertTrue(item.selected)
                    self.assertEqual(item.state, text)

    def test_text_outside_the_selection_is_not_checked(self):
        for prompt in ("classify\u0301\u0301\u0301\u0301\u0301 <route-input>택배가 언제 도착하나요?</route-input>",
                       "classify\ufdd0 <route-input>배송 조회 부탁해요</route-input>"):
            with self.subTest(prompt=ascii(prompt)):
                self.assertTrue(inputs.prepare(prompt, allow_excerpt=True).selected)


class Stub:
    def __init__(self):
        self.calls = []

    def decide(self, model, state, questions):
        self.calls.append((model, state, questions))
        qid, question = next(iter(questions.items()))
        return {qid: {"type": "choice", "choice": next(iter(question["criteria"])), "confidence": 0.98}}

    def embed(self, texts, *, query=False):
        self.calls.append(("embed", list(texts), query))
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, documents):
        self.calls.append(("rerank", query, list(documents)))
        return list(range(len(documents)))


class RouterPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Path(self.tmp.name) / "config.json"
        env = patch.dict(os.environ, {"AVDR_CONFIG": str(self.config), "AVDR_STATE_DIR": self.tmp.name}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        self.client = Stub()

    def route(self, prompt, settings):
        self.config.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
        with patch.object(router, "Client", return_value=self.client):
            return router.route(prompt)

    def test_labels_and_catalog_do_not_get_the_selected_text_rules(self):
        flagged = (TOKENS["gitlab-pat"], URI_SECRETS[0], KEYWORD_SECRETS[0], UNASSIGNED[0], MARK_RUNS[1])
        labels = {f"l{idx}": f"Topic {text}" for idx, text in enumerate(flagged)}
        catalog_entries = [{"name": f"t{idx}.tool", "description": f"Tool {text}"} for idx, text in enumerate(flagged)]
        self.assertEqual(router._labels({"labels": labels}), labels)
        records, _ = catalog.entries_with_examples({"catalog": catalog_entries})
        self.assertEqual(len(records), len(flagged))
        result = self.route("이 요청을 분류해 줘", {"labels": labels, "catalog": catalog_entries})
        self.assertFalse(result.failed)
        self.assertFalse(result.message.startswith("Invalid local settings"))
        self.assertIn("| label: l0", result.message)

    def test_a_label_with_a_newly_covered_character_falls_back_to_default_routing(self):
        result = self.route("이 요청을 분류해 줘", {"labels": {"shipping": "Delivery\u17b4", "other": "Other"}})
        # v0.11.0 (D010): the notice names the rejected key and its range, never the label.
        expected = "Invalid local settings (labels: " + router._LABELS_RANGE + "); using default routing. "
        self.assertTrue(result.message.startswith(expected), ascii(result.message[:300]))
        self.assertNotIn("Delivery", result.message)
        self.assertIn("| task: ", result.message)

    def test_selected_secret_is_never_sent(self):
        for text in (TOKENS["gitlab-pat"], URI_SECRETS[2], KEYWORD_SECRETS[4], UNASSIGNED[0], MARK_RUNS[0]):
            with self.subTest(text=ascii(text)):
                self.client.calls.clear()
                self.route(f"classify <route-input>{text}</route-input>", {"allow_selected_text": True})
                sent = repr(self.client.calls)
                self.assertIn("Local intent descriptors: classification or tagging", sent)
                self.assertNotIn(ascii(text)[1:-1], sent)
                self.assertNotIn(text, sent)

    def test_benign_selected_text_is_still_sent(self):
        self.route("classify <route-input>Raise the token limit</route-input>", {"allow_selected_text": True})
        self.assertEqual(self.client.calls[0][1], "Raise the token limit")


if __name__ == "__main__":
    unittest.main()
