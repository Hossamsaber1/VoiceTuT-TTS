"""Pronunciation rules: replace a written term with the way it should be read.

A rules file has one rule per line, ``term => reading``. Blank lines and lines starting
with ``#`` are ignored. Terms match whole words only, longest term first, and case-insensitively
(a rule written in the exact case of the text wins)::

    # course vocabulary
    ونشغل الـ Tests => ونعمل Testing
    مسببتش => ما سبّبِتش
    Kubernetes => كوبرنيتيس

Use them through :class:`~voicetut_tts.normalization.NormalizerConfig` (``lexicon_path``),
the ``--lexicon`` CLI flag, or the ``VOICETUT_LEXICON`` environment variable of the server.
"""

from __future__ import annotations

import re
from typing import Dict, Mapping, Optional, Pattern

# a "word character" for matching: letters, digits, underscore, and Arabic diacritics
_WORD = r"[\wً-ْٰ]"


class PronunciationError(ValueError):
    """A rules file line is not in the ``term => reading`` form."""


def parse_rules(source: str) -> Dict[str, str]:
    """Parse ``term => reading`` lines into an ordered dict."""
    rules: Dict[str, str] = {}
    for number, raw in enumerate(source.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        term, sep, reading = line.partition("=>")
        term, reading = term.strip(), reading.strip()
        if not sep or not term or not reading:
            raise PronunciationError(
                f"line {number}: write each rule as 'term => reading', got {raw!r}")
        rules[term] = reading
    return rules


def load_rules(path: str) -> Dict[str, str]:
    with open(path, encoding="utf-8-sig") as f:
        return parse_rules(f.read())


class Pronunciations:
    """A set of rules compiled into one regular expression."""

    def __init__(self, rules: Optional[Mapping[str, str]] = None):
        self._rules: Dict[str, str] = {}
        self._pattern: Optional[Pattern[str]] = None
        if rules:
            self.update(rules)

    def update(self, rules: Mapping[str, str]) -> None:
        self._rules.update({k.strip(): v.strip() for k, v in rules.items() if k.strip()})
        self._lower = {k.lower(): v for k, v in self._rules.items()}
        terms = sorted(self._rules, key=len, reverse=True)
        self._pattern = (re.compile(f"(?<!{_WORD})(?:{'|'.join(map(re.escape, terms))})(?!{_WORD})",
                                    re.IGNORECASE) if terms else None)

    def apply(self, text: str) -> str:
        if not self._pattern:
            return text
        # an exact-case rule wins; otherwise rules match case-insensitively ("jenkins", "JENKINS")
        return self._pattern.sub(
            lambda m: self._rules.get(m.group(0)) or self._lower[m.group(0).lower()], text)

    def __len__(self) -> int:
        return len(self._rules)

    def __bool__(self) -> bool:
        return bool(self._rules)
