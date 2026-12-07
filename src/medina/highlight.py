"""Turn highlight spans into a short, HTML-safe snippet."""

from __future__ import annotations

import html
from collections.abc import Sequence


def snippet_html(text: str, spans: Sequence[tuple[int, int]], width: int = 280) -> str:
    """A window of about ``width`` characters around the first match.

    Matched spans are wrapped in ``<mark>``. All text is HTML-escaped, so the
    result can be inserted into a page as-is.
    """
    if not text:
        return ""
    if spans:
        start = max(0, spans[0][0] - width // 4)
        end = min(len(text), start + width)
        start = max(0, min(start, end - width))
    else:
        start, end = 0, min(len(text), width)
    # Do not cut through a word at the window edges.
    if start > 0:
        space = text.find(" ", start, min(end, start + 30))
        if space != -1:
            start = space + 1
    if end < len(text):
        space = text.rfind(" ", max(start, end - 30), end)
        if space != -1:
            end = space

    parts: list[str] = []
    pos = start
    for s, e in spans:
        if e <= start or s >= end:
            continue
        s, e = max(s, pos), min(e, end)
        if s >= e:
            continue
        parts.append(html.escape(text[pos:s]))
        parts.append(f"<mark>{html.escape(text[s:e])}</mark>")
        pos = e
    parts.append(html.escape(text[pos:end]))
    prefix = "… " if start > 0 else ""
    suffix = " …" if end < len(text) else ""
    return prefix + "".join(parts) + suffix
