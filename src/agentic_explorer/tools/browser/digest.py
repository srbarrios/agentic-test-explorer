"""Was the element a step acted on part of what the agent had been shown?

After each browser command (and from ``get_dom_snapshot``) the agent receives a digest of the
page: at most ``max_elems`` (80) of the up to 150 elements the engine extracted. A selector the
agent picked for an element beyond that cap, or guessed after a miss, is one the model never
saw. If a generated spec replays it, a reader should know.

For every step with a selector the tape records ``in_digest`` (``true`` / ``false``) and
``digest`` (``{"shown": 80, "total": 143}``). It is a best-effort text check against the digest
the agent actually had, so it can say ``true`` for a very common word; a selector that says
nothing specific (``button``) is left undecided and records nothing.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

_STATE: Dict[str, Dict[str, Any]] = {}  # mission thread -> the digest the agent last saw

# [attr=value], [attr="value"], [attr='value'] (with ~ | ^ $ * operators)
_ATTR_VALUE_RE = re.compile(r"""\[\s*[^\]=\s~|^$*]+\s*[~|^$*]?=\s*(?:"([^"]*)"|'([^']*)'|([^\]\s]+))\s*\]""")
_ID_RE = re.compile(r"#([A-Za-z0-9_-]+)")
_CLASS_RE = re.compile(r"\.([A-Za-z_][\w-]*)")  # values and texts were already taken out of the string
_HAS_TEXT_RE = re.compile(r""":(?:has-)?text\(\s*(?:"([^"]*)"|'([^']*)')\s*\)""")
_TEXT_ENGINE_RE = re.compile(r"""(?:^|\s)text\s*=\s*(?:"([^"]*)"|'([^']*)'|(.+))$""")
_MIN_TOKEN = 2


def remember(thread_id: str, text: str, *, shown: int, total: int) -> None:
    """Record the digest the agent has just been shown."""
    _STATE[thread_id] = {"text": text, "shown": shown, "total": total}


def current(thread_id: str) -> Optional[Dict[str, Any]]:
    return _STATE.get(thread_id)


def forget_all() -> None:
    _STATE.clear()


def _first(groups: Sequence[Optional[str]]) -> str:
    return next((g for g in groups if g), "")


def selector_tokens(selector: str) -> List[str]:
    """The specific parts of ``selector`` (attribute values, ids, texts), lowercased, in order."""
    if not selector:
        return []
    tokens: List[str] = [_first(m.groups()).strip() for m in _ATTR_VALUE_RE.finditer(selector)]
    rest = _ATTR_VALUE_RE.sub(" ", selector)  # an id inside a value (href='#top') is not an id
    texts = [_first(m.groups()).strip() for m in _HAS_TEXT_RE.finditer(rest)]
    rest = _HAS_TEXT_RE.sub(" ", rest).strip()
    engine_text = _TEXT_ENGINE_RE.search(rest)
    if engine_text:  # text=Foo: whatever it says is text, not an id or a class
        texts.append(_first(engine_text.groups()).strip())
        rest = rest[:engine_text.start()]
    tokens += [m.group(1) for m in _ID_RE.finditer(rest)]
    tokens += [m.group(1) for m in _CLASS_RE.finditer(rest)]
    tokens += texts
    seen: List[str] = []
    for token in (t.lower() for t in tokens):
        if len(token) >= _MIN_TOKEN and token not in seen:
            seen.append(token)
    return seen


def in_digest(selector: str, digest_text: Optional[str]) -> Optional[bool]:
    """Whether every specific part of ``selector`` appears in ``digest_text``.

    ``None`` when the selector says nothing specific to look for; ``False`` when there was no
    digest at all (the agent had been shown nothing).
    """
    tokens = selector_tokens(selector)
    if not tokens:
        return None
    if not digest_text:
        return False
    haystack = digest_text.lower()
    return all(token in haystack for token in tokens)


def unseen_targets(tape: Sequence[Mapping[str, Any]]) -> int:
    """How many recorded steps acted on an element outside the digest the agent was shown."""
    return sum(1 for entry in tape if entry.get("in_digest") is False)


_DIGEST_LINE_RE = re.compile(r"sel='([^']*)' label='([^']*)'")
_POSITION_RE = re.compile(r":nth-of-type\(\d+\)")


def _wanted_text(selector: str) -> str:
    """The visible text a ``has-text()`` / ``text=`` selector looks for ('' for any other selector)."""
    selector = _ATTR_VALUE_RE.sub(" ", selector or "")
    for match in _HAS_TEXT_RE.finditer(selector):
        return _first(match.groups()).strip()
    engine_text = _TEXT_ENGINE_RE.search(selector.strip())
    return _first(engine_text.groups()).strip() if engine_text else ""


def label_hint(selector: str, digest_text: Optional[str]) -> Optional[str]:
    """Why a text selector missed, when the digest has an element *labelled* with that text.

    ``has-text`` / ``text=`` match visible text, but the digest label also comes from ``aria-label``
    and attributes. An agent that clicks ``button:has-text('Close')`` on ``<button aria-label="Close">×``
    times out and tends to report its own selector as an app bug; this says what to try instead.
    """
    wanted = _wanted_text(selector)
    if not wanted or not digest_text:
        return None
    for match in _DIGEST_LINE_RE.finditer(digest_text):
        element, label = match.groups()
        if label.strip().lower() == wanted.lower():
            shown = _POSITION_RE.sub("", element.split(" > ")[-1])
            return (
                f"no visible text matched '{wanted}', but the digest lists an element labelled '{label}' ({shown}). "
                f"{selector.split(':')[0] or 'has-text'} selectors match visible text only and that label may come from "
                f"its aria-label: try [aria-label='{label}'] (or its [data-test-subj] / #id). "
                "A timeout here is your selector, not an app bug."
            )
    return None
