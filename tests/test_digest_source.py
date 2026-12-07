"""The digest the agent sees always comes from the pruned DOM walk.

The code used to try Playwright's accessibility tree first, but the project pins ``playwright~=1.58.0``,
where ``Page.accessibility`` does not exist, so that path could never run and every digest was the DOM walk
anyway. It was removed instead of being documented as "primary"."""

import pytest

from agentic_explorer.tools.browser import engine


class _Page:
    """A page with a booby-trapped ``accessibility`` attribute and a scripted DOM walk."""

    url = "https://app.test/"

    def __init__(self, walk=None, fail=None):
        self._walk, self._fail = walk, fail
        self.accessibility_touched = False

    @property
    def accessibility(self):
        self.accessibility_touched = True
        raise AssertionError("the accessibility tree must not be used")

    async def title(self):
        return "App"

    async def evaluate(self, js, args):
        if self._fail:
            raise RuntimeError(self._fail)
        return dict(self._walk)


WALK = {"url": "https://app.test/", "title": "App", "elements": [
    {"tag": "button", "role": None, "selector": "button#save", "interactive": True, "testSubj": None, "id": "save",
     "name": None, "text": "Save", "noName": None}]}


async def test_the_digest_is_the_dom_walk_and_never_asks_for_the_accessibility_tree():
    page = _Page(walk=WALK)
    snap = await engine.extract_dom_snapshot(page)
    assert snap["source"] == "dom_walk" and snap["elements"][0]["selector"] == "button#save"
    assert page.accessibility_touched is False


async def test_a_page_that_cannot_be_walked_gives_an_error_snapshot_not_an_exception():
    snap = await engine.extract_dom_snapshot(_Page(fail="Execution context was destroyed"))
    assert snap["source"] == "error" and snap["elements"] == [] and "destroyed" in snap["error"]


def test_the_formatter_has_one_layout():
    text = engine._format_snapshot_for_llm({"url": "u", "title": "t", "source": "dom_walk", "elements": WALK["elements"]})
    assert "SOURCE: dom_walk" in text
    assert "* [0] <button> role=None sel='button#save' label='save'" in text


def test_the_dead_accessibility_tree_code_is_gone():
    assert not hasattr(engine, "_flatten_ax_tree")
    assert not hasattr(engine, "_AX_INTERACTIVE_ROLES")


# --- against a real browser (skipped where Chromium is not installed) -------------------------------

async def test_a_real_page_is_digested_by_the_dom_walk():
    pytest.importorskip("playwright.async_api")
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(headless=True)
        except Exception as exc:  # pragma: no cover - depends on the machine
            pytest.skip(f"Chromium is not installed: {exc}")
        try:
            page = await browser.new_page()
            await page.set_content('<h1>Title</h1><button data-test-subj="go">Go</button><a href="/x">Link</a>')
            snap = await engine.extract_dom_snapshot(page)
        finally:
            await browser.close()
    assert snap["source"] == "dom_walk"
    assert any(e.get("testSubj") == "go" for e in snap["elements"])
