import re
from typing import Any


_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """Normalize resume text for DistilBERT input."""
    if text is None:
        return ""
    # pandas may give NaN values
    if isinstance(text, float):
        if text != text:  # NaN check without importing numpy
            return ""

    text = str(text).lower()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text

