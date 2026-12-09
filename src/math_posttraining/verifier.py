"""Conservative GSM8K final-answer verifier. Never executes model text."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
_MARKER = re.compile(r"####|final answer\s*[:：]|\\boxed\{", re.I)
_ENDING = re.compile(r"\s*\$?(" + _NUMBER + r")\$?[ \t]*[.!]?[ \t]*$")
_ANGLE = re.compile(r"<[ \t]*(" + _NUMBER + r")[ \t]*>[ \t]*[.!]?")
_BOXED = re.compile(r"\s*(" + _NUMBER + r")\s*\}")


def normalize_number(value: str) -> Fraction | None:
    value = value.strip()
    if not re.fullmatch(_NUMBER, value):
        return None
    value = value.replace(",", "")
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            return Fraction(Decimal(numerator)) / Fraction(Decimal(denominator))
        return Fraction(Decimal(value))
    except (InvalidOperation, ZeroDivisionError, ValueError):
        return None


def extract_answer(text: str) -> str | None:
    """Return the last explicitly marked numeric answer; reject unmarked prose."""
    markers = list(_MARKER.finditer(text))
    for marker in reversed(markers):
        suffix = text[marker.end():].lstrip(" \t")
        if marker.group() == r"\boxed{":
            match = _BOXED.match(suffix)
        else:
            line = suffix.split("\n", 1)[0].strip()
            match = _ENDING.fullmatch(line) or _ANGLE.fullmatch(line)
        if match is not None:
            return match[1]
        # A malformed final marker invalidates an earlier candidate. A nested
        # numeric box, if present, is already considered by the reverse scan.
        return None
    return None


def is_correct(completion: str, reference: str) -> bool:
    prediction = extract_answer(completion)
    target = extract_answer(reference) or reference.strip()
    left = normalize_number(prediction) if prediction is not None else None
    right = normalize_number(target)
    return left is not None and right is not None and left == right
