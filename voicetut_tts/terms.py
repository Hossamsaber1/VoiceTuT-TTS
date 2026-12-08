"""Read English tech terms the way an Egyptian instructor says them.

Course scripts for IT, DevOps, cloud and AI mix Egyptian Arabic with English terms. The
voice model reads Latin letters with an English-ish guess, which goes wrong for acronyms
("IAM", "EKS"), commands ("chmod", "kubectl"), mixed tokens ("EC2", "S3", "IPv4") and names
whose spelling hides how they are said ("nginx", "Kubernetes", "PyTorch"). This module turns
each term into the Arabic-letter reading that the model says correctly:

1. **Lexicon.** ``data/tech_lexicon.txt`` ships ~500 terms (``term => reading``), matched
   whole-word and case-insensitively, longest first. A user's own rules (``VOICETUT_LEXICON``,
   ``--lexicon``, the web UI) are applied before it, so they always win.
2. **Plurals.** ``Pods``, ``Clusters``: the singular's reading plus ``ز``.
3. **Acronyms.** An all-caps token of 2-6 letters that is not in the lexicon is spelled with
   Arabic letter names: ``IAM`` -> ``آي إيه إم``. Letters followed by digits (``EC2``, ``S3``,
   ``L7``) are spelled the same way with the digits read in English.
4. **Unknown words** follow ``unknown`` (``"latin"`` keeps them as written for the model to
   read; ``"arabic"`` transliterates them with :func:`transliterate`). Known English names
   (``Ahmed``) are left to the normalizer's name table.

``check_terms(text)`` lists every English term of a script with its final reading so a
script can be reviewed before it is rendered (``voicetut-voice check-terms script.txt``).
"""

from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from .pronunciation import load_rules

_HERE = os.path.dirname(os.path.abspath(__file__))
BUILTIN_LEXICON = os.path.join(_HERE, "data", "tech_lexicon.txt")

LETTERS = {
    "a": "إيه", "b": "بي", "c": "سي", "d": "دي", "e": "إي", "f": "إف", "g": "جي", "h": "إتش",
    "i": "آي", "j": "جاي", "k": "كاي", "l": "إل", "m": "إم", "n": "إن", "o": "أو", "p": "بي",
    "q": "كيو", "r": "آر", "s": "إس", "t": "تي", "u": "يو", "v": "في", "w": "دبليو", "x": "إكس",
    "y": "واي", "z": "زد",
}
DIGITS = ["زيرو", "وان", "تو", "ثري", "فور", "فايف", "سيكس", "سيفن", "إيت", "ناين"]

_AR = "ء-ي٠-٩ً-ْٰ"
# a Latin "word" for this module: letters and digits, with the inner ".+#-" of names like
# Node.js, C++, C#, gpt-4 (a trailing "." is sentence punctuation, not part of the term)
_TOKEN = re.compile(r"(?<![\w.])[A-Za-z][A-Za-z0-9]*(?:[.+#-][A-Za-z0-9+#]+)*[+#]*")
_ACRONYM = re.compile(r"[A-Z]{2,6}")
_LETTERS_DIGITS = re.compile(r"([A-Za-z]{1,5})(\d{1,3})")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# Arabic article written before an English term, spaced or joined, with or without tatweel:
# "ال code", "الـ code", "لل image", "للـ image", "بال X", "فال X", "وال X", "للimage", "الcode",
# the one-letter prepositions with tatweel: "بـ Docker", "لـ Tokens", "كـ Code", and the
# conjunctions glued to a term: "وnpm", "فdocker", "وبpython" (read as "وإن بي إم", "فدوكر");
# a spaced "و docker" stays a word of its own, as before
_ARTICLE_EN = re.compile(
    rf"(?<![{_AR}])(?:(?:([وفبك]?ال|[وف]?لل|[وف]?بال)ـ?|([وف]?[بلك])ـ?)\s*(?=[A-Za-z.])"
    rf"|([وف])(?=[A-Za-z]))")
_MARK = "⁣"                                     # invisible separator, removed again


def spell(token: str) -> str:
    """Spell letters (and digits) one by one: 'IAM' -> 'آي إيه إم', 'EC2' -> 'إي سي تو'."""
    out = []
    for ch in token:
        if ch.isdigit():
            out.append(DIGITS[int(ch)])
        elif ch.lower() in LETTERS:
            out.append(LETTERS[ch.lower()])
    return " ".join(out)


def say_digits(num: str) -> str:
    return " ".join(DIGITS[int(d)] for d in num if d.isdigit())


# ------------------------------------------------------------------ transliteration
_MULTI = [
    ("tion", "شن"), ("sion", "جن"), ("ture", "تشر"), ("ough", "و"), ("igh", "اي"),
    ("sch", "سك"), ("tch", "تش"), ("ph", "ف"), ("sh", "ش"), ("ch", "تش"), ("th", "ث"),
    ("ck", "ك"), ("qu", "كو"), ("ng", "نج"), ("oo", "و"), ("ee", "ي"), ("ea", "ي"),
    ("ai", "ي"), ("ay", "اي"), ("ey", "اي"), ("ei", "اي"), ("ie", "ي"), ("ou", "او"),
    ("ow", "او"), ("oi", "وي"), ("oy", "وي"), ("au", "و"), ("aw", "و"), ("ue", "يو"),
]
_ONE = {
    "b": "ب", "d": "د", "f": "ف", "g": "ج", "h": "ه", "j": "ج", "k": "ك", "l": "ل", "m": "م",
    "n": "ن", "p": "ب", "q": "ك", "r": "ر", "s": "س", "t": "ت", "v": "ف", "w": "و", "x": "كس",
    "z": "ز", "a": "ا", "e": "ي", "i": "ي", "o": "و", "u": "و", "y": "ي",
}
_INITIAL = {"a": "ا", "e": "إ", "i": "إ", "o": "أو", "u": "أ"}


def _translit_word(word: str) -> str:
    w = word.lower()
    magic = ""
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        # silent final e: it softens c/g and lengthens the vowel before ("base", "fire", "code")
        if w[-3] in "aiou" and w[-4] not in "aeiou":
            magic = {"a": "ي", "i": "اي", "o": "و", "u": "يو"}[w[-3]]
            w = w[:-3] + "@" + w[-2]
        else:
            w = w[:-1]
        w = re.sub(r"c$", "s", w)
        w = re.sub(r"g$", "j", w)
    if w.endswith("er") and len(w) > 3:
        w = w[:-2] + "r"                              # "packer" -> "packr"
    out, i = [], 0
    if w and w[0] in "aeiou":                         # a word starting with a vowel needs an alef
        for k, v in _MULTI:
            if k[0] in "aeiou" and w.startswith(k):
                out.append("أ" + v[1:] if v.startswith("ا") else "ا" + v)
                i = len(k)
                break
        else:
            out.append(_INITIAL[w[0]])
            i = 1
    while i < len(w):
        ch = w[i]
        if i > 0 and ch == w[i - 1] and ch not in "aeiouy":
            i += 1; continue                          # double consonant
        for k, v in _MULTI:
            if w.startswith(k, i):
                out.append(v)
                i += len(k); break
        else:
            if ch == "@":
                out.append(magic)
            elif ch == "c":
                out.append("س" if w[i + 1:i + 2] in ("e", "i", "y") else "ك")
            elif ch.isdigit():
                out.append(DIGITS[int(ch)] + " ")
            else:
                out.append(_ONE.get(ch, ""))
            i += 1
    return "".join(out).strip()


def transliterate(word: str) -> str:
    """Rule-based English -> Egyptian-Arabic spelling ('Grafana' -> 'جرافانا'); camelCase
    and dashed names are split into parts first ('LangChain' -> 'لانج تشاين')."""
    parts = [p for p in re.split(r"[-_.]", _CAMEL.sub(" ", word).replace(" ", "-")) if p]
    return " ".join(_translit_word(p) for p in parts)


# ------------------------------------------------------------------ the reader
class TermReader:
    """Turn the English terms of a (mostly Arabic) text into their spoken Arabic form."""

    def __init__(self, lexicon_path: Optional[str] = BUILTIN_LEXICON, unknown: str = "latin",
                 names: Optional[Callable[[str], Optional[str]]] = None):
        if unknown not in ("latin", "arabic"):
            raise ValueError("unknown must be 'latin' or 'arabic'")
        self.unknown = unknown
        self._names = names or (lambda w: None)
        self._rules: Dict[str, str] = {}
        self._pattern: Optional[re.Pattern] = None
        if lexicon_path and os.path.exists(lexicon_path):
            self.update(load_rules(lexicon_path))

    def update(self, rules: Mapping[str, str]) -> None:
        self._rules.update({k.strip().lower(): v.strip() for k, v in rules.items() if k.strip()})
        multi = sorted((k for k in self._rules if not re.fullmatch(r"[a-z][a-z0-9]*", k)),
                       key=len, reverse=True)
        self._pattern = (re.compile(rf"(?<![\w.])(?:{'|'.join(map(re.escape, multi))})(?![\w+#])",
                                    re.IGNORECASE) if multi else None)

    def __len__(self) -> int:
        return len(self._rules)

    # one token -> (reading, how)
    def read_token(self, token: str) -> Tuple[str, str]:
        low = token.lower()
        if low in self._rules:
            return self._rules[low], "lexicon"
        for suffix, add, end in (("ies", "y", "ز"), ("es", "", "ِز"), ("s", "", "ز")):
            stem = low[: -len(suffix)] + add          # Pods -> بودز, Policies -> بوليسيز
            if low.endswith(suffix) and len(stem) > 1 and stem in self._rules:
                if re.search(r"[A-Za-z]", self._rules[stem]):
                    return token, "plural"            # kept in Latin on purpose (Charts)
                return self._rules[stem] + end, "plural"
        if _ACRONYM.fullmatch(token):
            return spell(token), "acronym"
        m = _LETTERS_DIGITS.fullmatch(token)
        if m and (m.group(1).isupper() or len(m.group(1)) <= 2):
            head = self._rules.get(m.group(1).lower()) or spell(m.group(1))
            return f"{head} {say_digits(m.group(2))}", "letters+digits"
        if re.search(r"[-.]", token):                 # gpt-4, scikit-learn, v1-beta: part by part
            parts = [p for p in re.split(r"[-.]", token) if p]
            readings = [self.read_token(p) if not p.isdigit() else (say_digits(p), "digits")
                        for p in parts]
            return " ".join(r for r, _ in readings), "+".join(sorted({h for _, h in readings}))
        name = self._names(token)
        if name:
            return name, "name"
        if self.unknown == "arabic":
            return transliterate(token), "transliterated"
        return token, "unknown"

    def read(self, text: str, report: Optional[List[Tuple[str, str, str]]] = None) -> str:
        # "لل code", "الـ image", "للimage": mark the Arabic article in front of an English term
        text = _ARTICLE_EN.sub(lambda m: (m.group(1) or m.group(2) or m.group(3)) + _MARK, text)

        def lex(m):
            reading = self._rules[m.group(0).lower()]
            if report is not None:
                report.append((m.group(0), reading, "lexicon"))
            return reading

        if self._pattern is not None:
            text = self._pattern.sub(lex, text)

        def tok(m):
            reading, how = self.read_token(m.group(0))
            if report is not None:
                report.append((m.group(0), reading, how))
            return reading

        text = _TOKEN.sub(tok, text)
        # the article joins an Arabic reading ("للكود"); before a term left in Latin it stays
        # a separate word with a space, never glued to the Latin letters
        text = re.sub(rf"{_MARK}\s*(?=[{_AR}])", "", text)
        return text.replace(_MARK, " ")


def check_terms(text: str, normalizer=None) -> List[Tuple[str, str, str]]:
    """Every English term of `text` with its final reading and where it came from
    ('lexicon', 'plural', 'acronym', 'letters+digits', 'name', 'unknown', 'transliterated'),
    once per term, in order of first appearance."""
    from .normalization import ArabicNormalizer, NormalizerConfig
    norm = normalizer or ArabicNormalizer(NormalizerConfig(speak_terms=True))
    seen, out = set(), []
    for term, reading, how in norm.explain_terms(text):
        if term.lower() not in seen:
            seen.add(term.lower())
            out.append((term, reading, how))
    return out
