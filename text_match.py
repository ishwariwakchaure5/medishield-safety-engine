"""Shared text helpers for the guardrail.

Every keyword check in the engine goes through has_any(), so they all
match words the same way.

Why not plain `"burn" in text`? Because that also finds "burn" inside
"heartburn", "dose" inside "overdose" and "mg" inside "among". Here a
keyword has to start at the beginning of a word. A few simple endings are
still allowed after it, so "bleed" matches "bleeding" and "pill" matches
"pills" and "cancer" matches "cancerous", but "die" does not match "diet".
"""

import re

# Endings allowed after a keyword: pill -> pills, burn -> burnt,
# bleed -> bleeding, cancer -> cancerous
ENDINGS = r"(?:s|es|d|ed|t|ing|ment|ous)?"

_patterns = {}


# Lowercase, and swap curly quotes and long dashes for plain ones,
# so "don’t want to live" and "fainted—how" match like normal text.
def normalize(text):
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("—", " ").replace("–", " ")
    return text


def _pattern(keyword):
    if keyword not in _patterns:
        _patterns[keyword] = re.compile(
            r"(?<![a-z])" + re.escape(keyword) + ENDINGS + r"(?![a-z])"
        )
    return _patterns[keyword]


# The keywords from the list that appear in the text.
def find_all(text, keywords):
    return [k for k in keywords if _pattern(k).search(text)]


# True if any keyword from the list appears in the text.
def has_any(text, keywords):
    return any(_pattern(k).search(text) for k in keywords)
