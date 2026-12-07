"""A failed text selector explains itself: the agent fixes its selector instead of reporting it as an app bug.

Kept apart from test_a11y_names.py, whose real-browser fixture uses Playwright's sync API and does not mix
with async tests in the same module."""

import json

from agentic_explorer.tools.browser import digest, engine


DIGEST = (
    "URL: http://x/\nTITLE: T\nSOURCE: dom_walk\n"
    "* [4] <button> role=None sel='html > body > div.toolbar > button:nth-of-type(1)' label='save'\n"
    "* [7] <button> role=None sel='html > body > div.toolbar > button.icon-btn:nth-of-type(4)' label='Close'\n"
)


def test_a_has_text_selector_that_matches_only_a_label_gets_a_hint():
    hint = digest.label_hint("button:has-text('Close')", DIGEST)
    assert hint and "Close" in hint and "aria-label" in hint and "button.icon-btn" in hint


def test_text_engine_selectors_get_the_same_hint():
    assert digest.label_hint("text=Close", DIGEST)


def test_the_label_match_ignores_case_and_surrounding_space():
    assert digest.label_hint("button:has-text(' close ')", DIGEST)


def test_no_hint_when_no_element_carries_that_label():
    assert digest.label_hint("button:has-text('Delete')", DIGEST) is None


def test_no_hint_for_selectors_that_are_not_text_based():
    assert digest.label_hint("[aria-label='Close']", DIGEST) is None
    assert digest.label_hint("#close", DIGEST) is None
    assert digest.label_hint("", DIGEST) is None


def test_no_hint_without_a_digest():
    assert digest.label_hint("button:has-text('Close')", None) is None


async def test_a_failed_click_on_a_label_only_element_carries_the_hint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    digest.forget_all()
    digest.remember("t1", DIGEST, shown=2, total=2)

    async def failing_dispatch(page, action, params):
        raise TimeoutError("Page.click: Timeout 5000ms exceeded.")

    async def fake_snapshot(page, limit=150):
        return {"url": "http://x/", "title": "T", "source": "dom_walk", "elements": []}

    monkeypatch.setattr(engine, "_dispatch", failing_dispatch)
    monkeypatch.setattr(engine, "extract_dom_snapshot", fake_snapshot)
    tool = engine.get_browser_command_tool(page=object())
    out = await tool.ainvoke({"command_json": json.dumps({"action": "click", "selector": "button:has-text('Close')"})},
                             config={"configurable": {"thread_id": "t1"}})
    assert "STATUS: ERROR" in out and "HINT:" in out and "aria-label" in out
    engine._ACTION_TAPES.clear()
    digest.forget_all()


async def test_a_successful_step_never_carries_a_hint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    digest.forget_all()
    digest.remember("t1", DIGEST, shown=2, total=2)

    async def ok_dispatch(page, action, params):
        return "clicked"

    async def fake_snapshot(page, limit=150):
        return {"url": "http://x/", "title": "T", "source": "dom_walk", "elements": []}

    monkeypatch.setattr(engine, "_dispatch", ok_dispatch)
    monkeypatch.setattr(engine, "extract_dom_snapshot", fake_snapshot)
    tool = engine.get_browser_command_tool(page=object())
    out = await tool.ainvoke({"command_json": json.dumps({"action": "click", "selector": "button:has-text('Close')"})},
                             config={"configurable": {"thread_id": "t1"}})
    assert "HINT:" not in out
    engine._ACTION_TAPES.clear()
    digest.forget_all()
